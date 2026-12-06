//! Direct paths an endpoint keeps off: the paths through another VPN.
//!
//! An endpoint offers every address of the machine as a direct-path candidate,
//! the address of a VPN it runs included. When both endpoints are on that VPN
//! the path through it works, often wins on RTT, and the connection ends up
//! tunnelled inside the other VPN: its overhead, its MTU and its relay if it
//! uses one, when a path of the endpoints' own was there to be had.
//!
//! [`DirectPathExclusion`] says which direct paths not to use: the ones through
//! a tunnel interface of the machine, and the ones in given networks.
//! [`PathExclusion`] applies it for one endpoint, in three places:
//!
//! - **The endpoint's own candidates.** An address the exclusion covers is not
//!   among the endpoint's direct addresses, so it is neither published nor
//!   offered for hole punching.
//! - **The remote's addresses.** An address whose path the exclusion covers is
//!   not sent to before a connection has a path, and takes no part in hole
//!   punching, as a client or as a server (noq's `nat_traversal_skip`), so no
//!   path to it opens.
//! - **Open paths.** A path the exclusion covers is never selected to carry
//!   data, does not count as the direct path a connection wants, and is closed
//!   by the client once the connection has its selected path. This is what
//!   holds when the remote opened the path, or when a path became excluded
//!   after it opened: a VPN came up, or stopped carrying the default route.
//!   The selected path is looked at again on every network change and on the
//!   periodic check of the connections.
//!
//! An exclusion is one endpoint's own: it keeps that endpoint from offering,
//! probing and selecting a path, not the remote from using it. Only the client
//! closes paths, so a path that the server alone excludes stays open if the
//! client opens it: the server answers the client's probes as any other, sends
//! on the relay path itself, and the client goes on sending on the path. A
//! connection is kept off a path when both endpoints exclude it.
//!
//! # Which tunnel interfaces
//!
//! netwatch says which interfaces are layer-3 tunnels
//! ([`netwatch::interfaces::Interface::is_tunnel`]). One of them is left
//! alone: **the one the default route goes through.** With a full-tunnel VPN
//! everything the machine sends leaves through the VPN, the relay connection
//! included, so there is no path to prefer and excluding its paths would only
//! take the direct ones away. The same holds for a PPPoE uplink, which is a
//! tunnel interface without being a VPN.
//!
//! Where the default route goes is asked of the OS, not read from the routing
//! table: the source address it picks for a public destination
//! ([`route_source`]) names the interface. That follows policy routing and the
//! `0.0.0.0/1` pair some VPNs install, which a look at the default route does
//! not. It is asked again on every network change and every
//! [`DEFAULT_ROUTE_CHECK_INTERVAL`], since a VPN can take the default route
//! over without any interface changing.
//!
//! # Which paths
//!
//! A path is through a tunnel interface when its local address is one of that
//! interface's. For an open path the OS reports the local address; for an
//! address not yet sent to, it is the source address the OS would pick
//! ([`route_source`] again). So a remote address behind a VPN's subnet route
//! is covered like the remote's own VPN address is.

use std::{
    net::{IpAddr, SocketAddr},
    sync::Mutex,
};

use ipnet::IpNet;
use n0_future::time::{Duration, Instant};
use rustc_hash::FxHashSet;
use tracing::debug;

use super::transports::FourTuple;

/// How long the answer to "which tunnel interface carries the default route"
/// is used before the OS is asked again.
const DEFAULT_ROUTE_CHECK_INTERVAL: Duration = Duration::from_secs(5);

/// The destinations whose route stands for the default route, one per family.
///
/// Documentation addresses (RFC 5737, RFC 3849): public as far as any routing
/// table is concerned, and no VPN configuration names them the way it may
/// name a well-known resolver. Nothing is sent to them.
const DEFAULT_ROUTE_PROBES: [SocketAddr; 2] = [
    SocketAddr::new(IpAddr::V4(std::net::Ipv4Addr::new(192, 0, 2, 1)), 9),
    SocketAddr::new(
        IpAddr::V6(std::net::Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 1)),
        9,
    ),
];

/// The direct paths an endpoint does not use.
///
/// Set with [`Builder::exclude_direct_paths`]. The default excludes nothing.
///
/// An excluded path is left out at every step: the endpoint does not offer or
/// publish its own addresses on it, does not send to or probe a remote address
/// over it, and never selects it to carry data. The relay path is never
/// excluded, so a connection whose only direct paths are excluded stays on the
/// relay.
///
/// Each endpoint applies its own exclusion. For a path to stay unused in both
/// directions, both endpoints exclude it.
///
/// [`Builder::exclude_direct_paths`]: crate::endpoint::Builder::exclude_direct_paths
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DirectPathExclusion {
    networks: Vec<IpNet>,
    tunnel_interfaces: bool,
}

impl DirectPathExclusion {
    /// An exclusion that covers nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Excludes the paths in `networks`: those to a remote address in one of
    /// them, and those from a local address in one of them.
    ///
    /// For what [`Self::tunnel_interfaces`] cannot tell is a VPN, such as one
    /// that presents an Ethernet-like interface.
    pub fn networks(mut self, networks: impl IntoIterator<Item = IpNet>) -> Self {
        self.networks = networks.into_iter().collect();
        self
    }

    /// Excludes the paths through the machine's tunnel interfaces: those of a
    /// VPN such as WireGuard, Tailscale, OpenVPN in tun mode or IPsec.
    ///
    /// The tunnel interface the default route goes through is not excluded:
    /// with a full-tunnel VPN every path leaves through it, the relay's too.
    ///
    /// Which interfaces are tunnels is the OS's word (interface type,
    /// point-to-point flag, or name on Apple platforms). A VPN with an
    /// Ethernet-like interface, such as ZeroTier, is not recognized: name its
    /// network in [`Self::networks`]. Neither is a tunnel interface with no
    /// address of its own, such as an unnumbered XFRM interface: a path is
    /// told by its local address, and one routed through that interface has
    /// another interface's. Name the network on its far side.
    pub fn tunnel_interfaces(mut self, exclude: bool) -> Self {
        self.tunnel_interfaces = exclude;
        self
    }

    fn in_networks(&self, ip: IpAddr) -> bool {
        self.networks.iter().any(|net| net.contains(&ip))
    }
}

/// Asks the OS which source address it would send to `remote` from.
type RouteSource = Box<dyn Fn(SocketAddr) -> Option<IpAddr> + Send + Sync>;

/// One endpoint's [`DirectPathExclusion`], applied. See the module docs.
pub(crate) struct PathExclusion {
    config: DirectPathExclusion,
    route_source: RouteSource,
    tunnels: Mutex<Tunnels>,
    /// Tunnel interfaces a test gives the machine, beside the ones it has.
    #[cfg(test)]
    test_tunnels: Mutex<Vec<Vec<IpAddr>>>,
}

impl std::fmt::Debug for PathExclusion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PathExclusion")
            .field("config", &self.config)
            .field("tunnels", &self.tunnels)
            .finish_non_exhaustive()
    }
}

/// What is known of the machine's tunnel interfaces.
#[derive(Debug, Default)]
struct Tunnels {
    /// The addresses of each tunnel interface that is up.
    interfaces: Vec<Vec<IpAddr>>,
    /// The addresses of those of [`Self::interfaces`] the default route does
    /// not go through: the local addresses of an excluded path.
    excluded: FxHashSet<IpAddr>,
    /// When [`Self::excluded`] was worked out, `None` once it is out of date.
    checked: Option<Instant>,
}

impl PathExclusion {
    pub(crate) fn new(config: DirectPathExclusion) -> Self {
        Self::with_route_source(config, Box::new(route_source))
    }

    fn with_route_source(config: DirectPathExclusion, route_source: RouteSource) -> Self {
        Self {
            config,
            route_source,
            tunnels: Default::default(),
            #[cfg(test)]
            test_tunnels: Default::default(),
        }
    }

    /// Gives the machine a tunnel interface with the addresses `addrs`, as of the next
    /// time the endpoint looks at its interfaces.
    #[cfg(test)]
    pub(crate) fn add_test_tunnel(&self, addrs: Vec<IpAddr>) {
        self.test_tunnels.lock().expect("poisoned").push(addrs);
    }

    /// Whether anything is excluded at all. When not, every check below is
    /// `false` without looking at anything.
    pub(crate) fn is_active(&self) -> bool {
        self.config.tunnel_interfaces || !self.config.networks.is_empty()
    }

    /// Takes the machine's current interfaces. Called when the network may
    /// have changed, which is also when the default route may have moved, so
    /// where it goes is asked again on the next check.
    pub(crate) fn set_interfaces(&self, state: &netwatch::netmon::State) {
        if !self.config.tunnel_interfaces {
            return;
        }
        let mut tunnels: Vec<Vec<IpAddr>> = state
            .interfaces
            .values()
            .filter(|iface| iface.is_up() && iface.is_tunnel())
            .map(|iface| {
                let mut addrs: Vec<_> =
                    iface.addrs().map(|net| net.addr().to_canonical()).collect();
                addrs.sort();
                addrs
            })
            .filter(|addrs| !addrs.is_empty())
            .collect();
        #[cfg(test)]
        tunnels.extend(self.test_tunnels.lock().expect("poisoned").iter().cloned());
        tunnels.sort();
        self.set_tunnels(tunnels);
    }

    /// Takes the addresses of each tunnel interface that is up.
    fn set_tunnels(&self, interfaces: Vec<Vec<IpAddr>>) {
        let mut tunnels = self.tunnels.lock().expect("poisoned");
        tunnels.interfaces = interfaces;
        tunnels.checked = None;
    }

    /// Whether `ip` is an address of a tunnel interface the default route
    /// does not go through.
    fn on_excluded_tunnel(&self, ip: IpAddr) -> bool {
        if !self.config.tunnel_interfaces {
            return false;
        }
        let mut tunnels = self.tunnels.lock().expect("poisoned");
        if tunnels.interfaces.is_empty() {
            return false;
        }
        let now = Instant::now();
        if tunnels
            .checked
            .is_none_or(|at| now.duration_since(at) >= DEFAULT_ROUTE_CHECK_INTERVAL)
        {
            let default_sources: Vec<IpAddr> = DEFAULT_ROUTE_PROBES
                .iter()
                .filter_map(|probe| (self.route_source)(*probe))
                .map(|ip| ip.to_canonical())
                .collect();
            let excluded: FxHashSet<IpAddr> = tunnels
                .interfaces
                .iter()
                .filter(|addrs| !addrs.iter().any(|addr| default_sources.contains(addr)))
                .flatten()
                .copied()
                .collect();
            if excluded != tunnels.excluded {
                debug!(
                    ?excluded,
                    "local addresses on tunnel interfaces, kept off direct paths"
                );
                tunnels.excluded = excluded;
            }
            tunnels.checked = Some(now);
        }
        tunnels.excluded.contains(&ip)
    }

    /// Whether a path from the local address `ip` is excluded: the address is
    /// in an excluded network or on an excluded tunnel interface.
    ///
    /// This is also the test for the endpoint's own direct address candidates.
    pub(crate) fn excludes_local(&self, ip: IpAddr) -> bool {
        if !self.is_active() {
            return false;
        }
        let ip = ip.to_canonical();
        self.config.in_networks(ip) || self.on_excluded_tunnel(ip)
    }

    /// Whether the path to `remote` is excluded, given its local address
    /// where the OS reported one. Without it, the local address is the source
    /// address the OS would pick for `remote`.
    pub(crate) fn excludes_path(&self, remote: SocketAddr, local: Option<IpAddr>) -> bool {
        if !self.is_active() {
            return false;
        }
        let remote = SocketAddr::new(remote.ip().to_canonical(), remote.port());
        if self.config.in_networks(remote.ip()) {
            return true;
        }
        match local.or_else(|| (self.route_source)(remote)) {
            Some(local) => self.excludes_local(local),
            None => false,
        }
    }

    /// Whether the path to the remote address `remote` is excluded, before
    /// any path to it exists.
    pub(crate) fn excludes_remote(&self, remote: SocketAddr) -> bool {
        self.excludes_path(remote, None)
    }

    /// Whether `path` is excluded. Only an IP path can be.
    pub(crate) fn excludes(&self, path: &FourTuple) -> bool {
        match path {
            FourTuple::Ip { remote, local } => self.excludes_path(*remote, *local),
            FourTuple::Relay { .. } | FourTuple::Custom { .. } => false,
        }
    }
}

/// The source address the OS would send to `remote` from, which names the
/// interface the route to `remote` leaves through.
///
/// Read off a UDP socket connected to `remote`: connecting one sends nothing,
/// it only fixes the route. This asks the routing the endpoint's own sockets
/// are subject to (policy rules included) and needs no privilege and no
/// per-platform routing API.
#[cfg(not(wasm_browser))]
fn route_source(remote: SocketAddr) -> Option<IpAddr> {
    use std::net::{Ipv4Addr, Ipv6Addr, UdpSocket};

    let unspecified: IpAddr = match remote {
        SocketAddr::V4(_) => Ipv4Addr::UNSPECIFIED.into(),
        SocketAddr::V6(_) => Ipv6Addr::UNSPECIFIED.into(),
    };
    let socket = UdpSocket::bind(SocketAddr::new(unspecified, 0)).ok()?;
    socket.connect(remote).ok()?;
    let ip = socket.local_addr().ok()?.ip().to_canonical();
    (!ip.is_unspecified()).then_some(ip)
}

/// A browser has no routes to ask about and no interfaces to exclude.
#[cfg(wasm_browser)]
fn route_source(_remote: SocketAddr) -> Option<IpAddr> {
    None
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    const LAN: &str = "192.168.1.10";
    const VPN: &str = "100.96.1.2";
    const VPN6: &str = "fd7a:115c:a1e0::2";

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    fn sock(s: &str) -> SocketAddr {
        s.parse().unwrap()
    }

    /// Routes as a list of (destination network, source address), first match
    /// wins, behind a lock so a test can change them.
    type Routes = Arc<Mutex<Vec<(IpNet, IpAddr)>>>;

    fn routes(table: &[(&str, &str)]) -> Routes {
        Arc::new(Mutex::new(
            table
                .iter()
                .map(|(net, src)| (net.parse().unwrap(), ip(src)))
                .collect(),
        ))
    }

    fn exclusion(config: DirectPathExclusion, routes: &Routes) -> PathExclusion {
        let routes = routes.clone();
        PathExclusion::with_route_source(
            config,
            Box::new(move |remote| {
                routes
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|(net, _)| net.contains(&remote.ip()))
                    .map(|(_, src)| *src)
            }),
        )
    }

    /// A machine on a LAN with a split-tunnel VPN beside it: the VPN's own
    /// network and one subnet route go through the tunnel.
    fn split_tunnel() -> Routes {
        routes(&[
            ("100.64.0.0/10", VPN),
            ("10.50.0.0/16", VPN),
            ("fd7a:115c:a1e0::/48", VPN6),
            ("0.0.0.0/0", LAN),
        ])
    }

    fn tunnels(excl: &PathExclusion) {
        excl.set_tunnels(vec![vec![ip(VPN), ip(VPN6)]]);
    }

    #[test]
    fn default_excludes_nothing() {
        let excl = exclusion(DirectPathExclusion::new(), &split_tunnel());
        tunnels(&excl);
        assert!(!excl.is_active());
        assert!(!excl.excludes_local(ip(VPN)));
        assert!(!excl.excludes_remote(sock("100.96.7.7:4000")));
        assert!(!excl.excludes_path(sock("100.96.7.7:4000"), Some(ip(VPN))));
    }

    #[test]
    fn tunnel_addresses_are_not_local_candidates() {
        let excl = exclusion(
            DirectPathExclusion::new().tunnel_interfaces(true),
            &split_tunnel(),
        );
        tunnels(&excl);
        assert!(excl.excludes_local(ip(VPN)));
        assert!(excl.excludes_local(ip(VPN6)));
        assert!(excl.excludes_local(ip("::ffff:100.96.1.2")));
        assert!(!excl.excludes_local(ip(LAN)));
        assert!(!excl.excludes_local(ip("203.0.113.9")));
    }

    #[test]
    fn remote_routed_through_tunnel_is_excluded() {
        let excl = exclusion(
            DirectPathExclusion::new().tunnel_interfaces(true),
            &split_tunnel(),
        );
        tunnels(&excl);
        // The remote's own VPN address, and its LAN address behind a subnet route.
        assert!(excl.excludes_remote(sock("100.96.7.7:4000")));
        assert!(excl.excludes_remote(sock("[::ffff:100.96.7.7]:4000")));
        assert!(excl.excludes_remote(sock("10.50.3.4:4000")));
        assert!(excl.excludes_remote(sock("[fd7a:115c:a1e0::7]:4000")));
        // What leaves through the LAN is not.
        assert!(!excl.excludes_remote(sock("192.168.1.20:4000")));
        assert!(!excl.excludes_remote(sock("198.51.100.7:4000")));
        // No route: nothing to exclude.
        assert!(!excl.excludes_remote(sock("[2001:db8::7]:4000")));
    }

    #[test]
    fn reported_local_address_decides_for_an_open_path() {
        let excl = exclusion(
            DirectPathExclusion::new().tunnel_interfaces(true),
            &split_tunnel(),
        );
        tunnels(&excl);
        // The route says tunnel, the path's own local address says LAN.
        assert!(!excl.excludes_path(sock("100.96.7.7:4000"), Some(ip(LAN))));
        // And the reverse: the remote sent to our VPN address from anywhere.
        assert!(excl.excludes_path(sock("198.51.100.7:4000"), Some(ip(VPN))));
        let path = FourTuple::Ip {
            remote: sock("198.51.100.7:4000"),
            local: Some(ip(VPN)),
        };
        assert!(excl.excludes(&path));
    }

    #[test]
    fn no_tunnel_interface_excludes_nothing() {
        let excl = exclusion(
            DirectPathExclusion::new().tunnel_interfaces(true),
            &split_tunnel(),
        );
        assert!(!excl.excludes_local(ip(VPN)));
        assert!(!excl.excludes_remote(sock("100.96.7.7:4000")));
    }

    /// With a full-tunnel VPN every route leaves through the tunnel, so its
    /// paths are left alone; a second, split-tunnel VPN beside it is still
    /// excluded.
    #[test]
    fn tunnel_with_the_default_route_is_not_excluded() {
        let full = "10.8.0.2";
        let table = routes(&[("100.64.0.0/10", VPN), ("0.0.0.0/0", full)]);
        let excl = exclusion(DirectPathExclusion::new().tunnel_interfaces(true), &table);
        excl.set_tunnels(vec![vec![ip(full)], vec![ip(VPN)]]);
        assert!(!excl.excludes_local(ip(full)));
        assert!(!excl.excludes_remote(sock("198.51.100.7:4000")));
        assert!(excl.excludes_local(ip(VPN)));
        assert!(excl.excludes_remote(sock("100.96.7.7:4000")));
    }

    /// A VPN that takes the default route over without an interface changing
    /// stops being excluded once the default route is looked at again.
    #[tokio::test(start_paused = true)]
    async fn default_route_is_looked_at_again() {
        let table = split_tunnel();
        let excl = exclusion(DirectPathExclusion::new().tunnel_interfaces(true), &table);
        tunnels(&excl);
        assert!(excl.excludes_local(ip(VPN)));

        *table.lock().unwrap() = vec![("0.0.0.0/0".parse().unwrap(), ip(VPN))];
        assert!(excl.excludes_local(ip(VPN)), "within the check interval");
        tokio::time::advance(DEFAULT_ROUTE_CHECK_INTERVAL).await;
        assert!(!excl.excludes_local(ip(VPN)));

        *table.lock().unwrap() = vec![("0.0.0.0/0".parse().unwrap(), ip(LAN))];
        tokio::time::advance(DEFAULT_ROUTE_CHECK_INTERVAL).await;
        assert!(excl.excludes_local(ip(VPN)));
    }

    /// New interfaces are taken at once, not at the next check.
    #[tokio::test(start_paused = true)]
    async fn interface_change_takes_effect_at_once() {
        let excl = exclusion(
            DirectPathExclusion::new().tunnel_interfaces(true),
            &split_tunnel(),
        );
        tunnels(&excl);
        assert!(excl.excludes_local(ip(VPN)));
        excl.set_tunnels(Vec::new());
        assert!(!excl.excludes_local(ip(VPN)));
        tunnels(&excl);
        assert!(excl.excludes_local(ip(VPN)));
    }

    #[test]
    fn networks_exclude_by_address() {
        let config = DirectPathExclusion::new().networks([
            "10.147.0.0/16".parse().unwrap(),
            "fd00:147::/32".parse().unwrap(),
        ]);
        let table = routes(&[("10.147.0.0/16", "10.147.0.3"), ("0.0.0.0/0", LAN)]);
        let excl = exclusion(config, &table);
        assert!(excl.is_active());
        // The endpoint's own address in the network.
        assert!(excl.excludes_local(ip("10.147.0.3")));
        assert!(!excl.excludes_local(ip(LAN)));
        // A remote address in it, whatever the route.
        assert!(excl.excludes_remote(sock("10.147.9.9:4000")));
        assert!(excl.excludes_remote(sock("[::ffff:10.147.9.9]:4000")));
        assert!(excl.excludes_remote(sock("[fd00:147::9]:4000")));
        assert!(excl.excludes_path(sock("10.147.9.9:4000"), Some(ip(LAN))));
        // A remote address outside it, on a path from an address in it.
        assert!(excl.excludes_path(sock("192.168.7.7:4000"), Some(ip("10.147.0.3"))));
        assert!(!excl.excludes_remote(sock("192.168.7.7:4000")));
    }

    #[test]
    fn relay_paths_are_never_excluded() {
        let excl = exclusion(
            DirectPathExclusion::new()
                .tunnel_interfaces(true)
                .networks(["0.0.0.0/0".parse().unwrap(), "::/0".parse().unwrap()]),
            &split_tunnel(),
        );
        let url: iroh_base::RelayUrl = "https://relay.example.com".parse().unwrap();
        let endpoint_id = iroh_base::SecretKey::from_bytes(&[7; 32]).public();
        assert!(!excl.excludes(&FourTuple::Relay { url, endpoint_id }));
        assert!(excl.excludes(&FourTuple::Ip {
            remote: sock("198.51.100.7:4000"),
            local: None,
        }));
    }

    /// The real lookup, against the one route every host has. On Windows this
    /// is also the check that a connected UDP socket reports its source.
    #[test]
    fn route_source_of_loopback() {
        assert_eq!(
            route_source(sock("127.0.0.1:9")),
            Some(ip("127.0.0.1")),
            "IPv4 loopback"
        );
        // A host without IPv6 has no route; one with it answers `::1`.
        let v6 = route_source(sock("[::1]:9"));
        assert!(v6.is_none() || v6 == Some(ip("::1")), "{v6:?}");
    }
}
