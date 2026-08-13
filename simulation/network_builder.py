from mn_wifi.net import \
    Mininet_wifi

from mininet.node import \
    RemoteController


def create_network(
    num_vehicles
):

    net = Mininet_wifi(
        controller=RemoteController
    )

    c1 = net.addController(
        'c1',
        ip='127.0.0.1',
        port=6633
    )

    c2 = net.addController(
        'c2',
        ip='127.0.0.1',
        port=6634
    )

    # ==========================================================
    # RSU LAYOUT — REDESIGNED 2026-07-22 for the 6x6/1000x1000m grid
    # (was 4 RSUs tuned for the old 5x5/800x800m grid; see git history /
    # this file's prior version for the old AP_RANGE 250->300 fix note).
    #
    # Problem with just scaling the old 4-RSU layout: the domain height
    # grew from 800m to 1000m (row F0..F5 replaced by an extra row, 0-5
    # instead of 0-4) while domain width stayed 500m (x:0-500 for c1,
    # x:500-1000 for c2, unchanged -- see generate_routes.py). Two RSUs
    # stacked vertically per domain (the old pattern) cannot cover a
    # 1000m-tall domain without either leaving corner dead zones or
    # pushing range far enough to leak deep into the neighbouring domain.
    #
    # New layout: 3 RSUs per domain, single column at the domain's
    # horizontal centre (x=250 for c1, x=750 for c2), stacked at
    # y=167/500/833 (dividing the 1000m height into three equal bands).
    # Verified programmatically (worst-case node/boundary distance across
    # all 36 grid junctions and all 6 boundary-crossing points at x=500):
    #   max distance to nearest same-domain RSU = 300.6m
    # AP_RANGE=320 gives a uniform ~19m safety margin over that worst
    # case -- comfortably covers every junction and every boundary
    # crossing point, with NO dead zone anywhere in the grid (this
    # directly addresses the examiner's dead-zone question). Reach past
    # the x=500 boundary is limited to ~70m each side (250+320=570 for
    # c1's boundary-side RSU; 750-320=430 for c2's), well short of the
    # neighbouring domain's own columns (c2's nearest column D starts at
    # x=600), so there is no contamination of the other domain's local
    # traffic -- only the intended overlap zone around the crossing
    # edges themselves.
    #
    # Channel plan: found by exhaustively searching all 3^6 channel
    # assignments for the assignment that (a) always differs between RSUs
    # whose coverage circles overlap at close range (<400m, same-domain
    # vertical neighbours) and (b) minimises same-channel overlap among
    # the weaker, far-diagonal cross-domain pairs (400-640m apart). Only
    # one such far-diagonal pair (ap2-ap5, the two domain-centre RSUs,
    # 500m apart) ends up sharing a channel -- documented here as a known,
    # minor, geometrically-unavoidable trade-off, not an oversight.
    #
    # FREQUENCY BAND — REVISED 2026-08-07 (post-defense revision, examiner
    # asked for the RSU/controller operating frequency to be stated
    # explicitly). Previously channel='1'/'6'/'11' with no mode/band set,
    # which mn_wifi/hostapd resolve to 2.4GHz (802.11b/g/n) by default --
    # a generic Wi-Fi band, not what real VANET V2I links use.
    #
    # First attempt (same date): channel 172/176/184 with mode='a', an
    # engineering approximation of the real IEEE 802.11p / DSRC 5.9GHz ITS
    # band (5.85-5.925GHz; centre freq = 5000+5*N MHz; real VANET V2I
    # deployments use this band, not generic Wi-Fi). EMPIRICALLY TESTED on
    # the actual Mininet-WiFi host via test_channel_quick.py and FAILED:
    # `iw dev` showed every ap<N>-wlan1 interface stuck at `type managed`
    # (never became `type AP`) and `pgrep hostapd` found zero running
    # hostapd processes -- hostapd never came up on any of the 6 APs at
    # those channel numbers on this host's regulatory domain/driver, with
    # no stderr surfaced by mn_wifi to explain why. Root cause not
    # isolated further (would need reading mn_wifi's generated hostapd
    # config/log directly, or an isolated channel=36 control test to check
    # whether 5GHz mode works at all on this mac80211_hwsim setup) --
    # deliberately not pursued further given the 5-day revision deadline.
    #
    # FALLBACK IN USE NOW: standard 5GHz UNII-1 channels 36/40/44 (20MHz-
    # wide 802.11a channels, mode='a'). VALIDATED on the actual Mininet-
    # WiFi host via test_channel_quick.py (2026-08-07, same day): all 6
    # ap<N>-wlan1 interfaces came up as `type AP` on the correct channel
    # (36->5180MHz, 40->5200MHz, 44->5220MHz, all inside the 5170-5330MHz
    # UNII-1 range), and `pgrep hostapd` showed all 6 hostapd processes
    # running (`hostapd -B mn<pid>_ap<N>-wlan1.apconf`). This is the
    # confirmed-working setting -- no further fallback needed.
    #
    # IMPORTANT: 36/40/44 are standard consumer/enterprise Wi-Fi channels,
    # NOT the licensed DSRC ITS band -- this must be reported plainly as
    # "5GHz Wi-Fi band (802.11a), not the DSRC/802.11p allocation used by
    # real VANET V2I deployments", per CLAUDE.md's Literature Justification
    # Requirement (case (c): pragmatic engineering substitution driven by
    # this host's tooling limitation, not literature-mandated).
    AP_RANGE = 320

    ap1 = net.addAccessPoint(
        'ap1', ssid='rsu1', mode='a', channel='36',
        position='250,167,0', range=AP_RANGE, protocols='OpenFlow13'
    )
    ap2 = net.addAccessPoint(
        'ap2', ssid='rsu2', mode='a', channel='40',
        position='250,500,0', range=AP_RANGE, protocols='OpenFlow13'
    )
    ap3 = net.addAccessPoint(
        'ap3', ssid='rsu3', mode='a', channel='36',
        position='250,833,0', range=AP_RANGE, protocols='OpenFlow13'
    )
    ap4 = net.addAccessPoint(
        'ap4', ssid='rsu4', mode='a', channel='44',
        position='750,167,0', range=AP_RANGE, protocols='OpenFlow13'
    )
    ap5 = net.addAccessPoint(
        'ap5', ssid='rsu5', mode='a', channel='40',
        position='750,500,0', range=AP_RANGE, protocols='OpenFlow13'
    )
    ap6 = net.addAccessPoint(
        'ap6', ssid='rsu6', mode='a', channel='44',
        position='750,833,0', range=AP_RANGE, protocols='OpenFlow13'
    )

    net.configureWifiNodes()

    stations = []

    for i in range(
        num_vehicles
    ):

        sta = net.addStation(
            f"sta{i}",
            position='0,0,0'
        )

        stations.append(sta)

    net.build()

    net.autoAssociation = True

    c1.start()
    c2.start()

    ap1.start([c1])
    ap2.start([c1])
    ap3.start([c1])

    ap4.start([c2])
    ap5.start([c2])
    ap6.start([c2])

    return net, stations