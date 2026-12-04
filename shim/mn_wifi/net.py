"""Headless replica of the Mininet-WiFi association bookkeeping used by main.py.

Reproduces mn_wifi (intrig-unicamp/mininet-wifi, default WirelessLink, no wmediumd
interference mode, no association-control method) as called through
Node_wifi.setPosition -> ConfigMobLinks -> Mobility.config_links:
  for each AP in creation order: if dist > ap.range and sta is associated to it -> disconnect;
  otherwise the AP is 'in range'.  Then for each in-range AP (same order):
  if sta is not associated -> associate (first in-range AP wins; sticky until out of range).
Stations are created at (0,0,0) and associated once during build(), as in
Mininet_wifi.configureWifiNodes/build.  Only the Python association state that main.py
reads (sta.wintfs[0].associatedTo.node.name) is modelled; no radio/kernel emulation.
"""
import math

class _Node:
    def __init__(self, name, position, rng=None):
        self.name = name
        self.position = [float(x) for x in position.split(',')]
        self.range = rng

class _ApIntf:
    def __init__(self, node): self.node = node; self.range = node.range

class _StaIntf:
    def __init__(self, node): self.node = node; self.associatedTo = None

class _Controller:
    def start(self): pass

class _AP(_Node):
    def start(self, ctrls): pass

class _Station(_Node):
    def __init__(self, name, position, net):
        super().__init__(name, position)
        self.net = net
        self.wintfs = {0: _StaIntf(self)}
    def _dist(self, ap):
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(self.position, ap.position)))
    def configLinks(self):
        intf = self.wintfs[0]
        in_range = []
        for ap in self.net.aps:
            api = self.net.ap_intf[ap.name]
            if self._dist(ap) > api.range:
                if intf.associatedTo is api:
                    intf.associatedTo = None
            else:
                in_range.append(api)
        for api in in_range:
            if intf.associatedTo is None:
                intf.associatedTo = api
    def setPosition(self, pos):
        self.position = [float(x) for x in pos.split(',')]
        self.configLinks()

class Mininet_wifi:
    def __init__(self, controller=None, **kw):
        self.aps, self.stations, self.ap_intf = [], [], {}
    def addController(self, *a, **k): return _Controller()
    def addAccessPoint(self, name, position='0,0,0', range=None, **kw):
        ap = _AP(name, position, float(range))
        self.aps.append(ap); self.ap_intf[name] = _ApIntf(ap)
        return ap
    def addStation(self, name, position='0,0,0', **kw):
        s = _Station(name, position, self); self.stations.append(s); return s
    def configureWifiNodes(self): pass
    def build(self):
        for s in self.stations: s.configLinks()
    def stop(self): pass
