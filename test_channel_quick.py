# test_channel_quick.py
#
# Standalone check for the 2026-08-07 frequency-band revision.
#
# HISTORY: channel 172/176/184 (mode='a', approximating the 5.9GHz DSRC
# band) was tried FIRST and FAILED this exact test on 2026-08-07 -- `iw
# dev` showed every ap<N>-wlan1 stuck at `type managed` and `pgrep
# hostapd` found no running hostapd process at all. Reverted to the
# current setting below: standard 5GHz UNII-1 channels 36/40/44
# (mode='a'), which are NOT the licensed DSRC band -- see the comment in
# simulation/network_builder.py for the full history and the honesty
# requirement this creates for the thesis write-up.
#
# Only builds the 6-RSU / 2-controller topology and immediately tears it
# down -- does NOT run SUMO, TraCI, or any training/evaluation loop. Use
# this to find out FAST whether hostapd on this machine accepts channels
# 36/40/44, before committing to a full `sudo python main.py` run.
#
# Usage (needs root, same as main.py):
#   sudo python3 test_channel_quick.py
#
# What to look for in the output:
#   - PASS: `iw dev` shows `type AP` (not `type managed`) for each
#     ap<N>-wlan1, and `pgrep -a hostapd` lists 6 running processes.
#   - FAIL: interfaces stay `type managed`, no hostapd processes found --
#     same failure mode as the 172/176/184 attempt. If 36/40/44 ALSO
#     fails, this mac80211_hwsim setup likely has no working 5GHz support
#     at all, and the only remaining honest fallback is reverting to
#     2.4GHz (channel 1/6/11, no mode set) and reporting the frequency
#     choice as a tooling limitation of this host, not a design choice.

import sys
import time

from simulation.network_builder import create_network


NUM_VEHICLES_FOR_TEST = 2  # just enough to confirm stations associate


def main():
    print("=== Quick channel/hostapd check (36/40/44, mode='a') ===")
    print("Building network...")

    try:
        net, stations = create_network(NUM_VEHICLES_FOR_TEST)
    except Exception as e:
        print(f"FAIL: create_network() raised an exception: {e}")
        sys.exit(1)

    # Give hostapd a moment to finish starting on each AP before we
    # check/tear down -- mirrors the settle time main.py implicitly gets
    # from its own startup sequence before the simulation loop begins.
    time.sleep(3)

    # Don't trust Python-side ap.ssid/ap.channel/ap.mode attributes -- on
    # this mn_wifi build they don't exist under those names (returned '?'
    # in an earlier run of this script). Ask the KERNEL/DRIVER directly
    # via `iw dev` inside each AP's network namespace instead. The FIRST
    # attempt (channel 172/176/184) showed every interface stuck at
    # `type managed` -- that is the actual failure signature, not the
    # absence of a "channel X" substring (which never appears in `iw dev`
    # for an interface that isn't actually running as an AP). So the
    # real check here is `type AP` vs `type managed`.
    print("\n=== iw dev output per AP (ground truth from the driver) ===")
    all_ok = True
    for ap in net.aps:
        out = ap.cmd("iw dev")
        print(f"\n--- {ap.name} ---")
        print(out.strip())

        # Find the block for THIS ap's own wlan1 interface and check its
        # type -- `iw dev` in a network namespace can still list other
        # namespaces' phys depending on mn_wifi's netns setup (as seen in
        # the previous run, every AP's `iw dev` listed all 6 phys), so
        # scope the type check to the line(s) near this AP's own
        # interface name where possible.
        own_iface = f"{ap.name}-wlan1"
        is_ap_type = False
        lines = out.splitlines()
        for i, line in enumerate(lines):
            if own_iface in line:
                # scan forward a few lines for "type AP" / "type managed"
                for follow in lines[i:i + 6]:
                    if "type AP" in follow:
                        is_ap_type = True
                        break
                    if "type managed" in follow:
                        is_ap_type = False
                        break
                break

        if not is_ap_type:
            print(f"  >> {own_iface} is NOT type AP (still 'managed' or "
                  f"not found) -- hostapd did not bring this AP up.")
            all_ok = False
        else:
            print(f"  >> {own_iface} confirmed type AP.")

    print("\n=== hostapd process check ===")
    hostapd_ps = net.aps[0].cmd("pgrep -a hostapd") if net.aps else ""
    hostapd_ps = hostapd_ps.strip()
    print(hostapd_ps or "(no hostapd process found -- FAILED to start)")
    if not hostapd_ps:
        all_ok = False

    print("\nStations built:", [s.name for s in stations])
    print(
        "\nAlso scroll up to the network-build output above for any "
        "hostapd stderr lines (e.g. 'Invalid channel', 'Unsupported "
        "channel', 'could not configure driver mode', 'DFS')."
    )

    if all_ok:
        print("\nPASS: all APs show type AP and hostapd is running. "
              "Double-check the frequency (MHz) shown in the iw dev "
              "output above lands in the 5170-5330MHz UNII-1 range "
              "(channels 36/40/44) as expected.")
    else:
        print("\nFAIL: at least one AP did not come up as type AP, or "
              "hostapd isn't running. If this is the SAME failure as the "
              "172/176/184 attempt, this mac80211_hwsim setup likely has "
              "no working 5GHz support at all -- the remaining honest "
              "fallback is reverting to 2.4GHz (channel 1/6/11, no mode "
              "set) and reporting that as a tooling limitation in the "
              "thesis, not a design choice.")

    print("\nTearing down...")
    net.stop()
    print("Done.")


if __name__ == "__main__":
    main()
