---
title: "Raise Lumen backup local-pref from 150 to 170 on LON-DC01-RTR01"
commit: 89e10de
date: 2026-12-21
devices: [LON-DC01-RTR01]
generated_by: netdocs docs-from-change (reviewed by a person before saving)
---

# Raise Lumen backup local-pref from 150 to 170 on LON-DC01-RTR01

Commit 89e10de changes route-map RM-FROM-LUMEN-IN permit 10 on LON-DC01-RTR01. The route-map now sets local-preference 170 instead of 150 on routes learned from the Lumen backup peer. Lumen routes are still below BT MPLS at 200.

## What changed

- Device LON-DC01-RTR01, route-map RM-FROM-LUMEN-IN permit 10: set local-preference changes from 150 to 170.

## Impact

Routes that LON-DC01-RTR01 learns through RM-FROM-LUMEN-IN carry local-pref 170 instead of 150. The Lumen backup path is more preferred than before, but it stays below the BT MPLS primary at 200 (per DD-003). Other policies on the router that compare local-pref may select paths differently. Existing sessions may need a soft refresh before the new value applies to routes already in the table.

## Docs to update

- **data/raw/design_docs/DD-003_bgp_policy_design.md, line 93:** The Lumen backup local-pref on LON-DC01-RTR01 is now 170, not 150.
    - Now: `| Lumen MPLS (backup) | 150 | Secondary path |`
    - Change to: `| Lumen MPLS (backup) | 170 | Secondary path |`

## Verification

1. show running-config | section route-map RM-FROM-LUMEN-IN and confirm permit 10 has set local-preference 170.
2. Apply the policy to the Lumen neighbor (172.16.1.2) with a soft inbound refresh, for example clear ip bgp 172.16.1.2 soft in.
3. show ip bgp neighbors 172.16.1.2 received-routes, then show ip bgp, and confirm Lumen-learned routes show LocPrf 170.
4. Confirm BT-learned routes still show LocPrf 200 and remain the best path where both exist.

## Rollback

1. Enter configuration mode: configure terminal.
2. route-map RM-FROM-LUMEN-IN permit 10
3. no set local-preference 170
4. set local-preference 150
5. end
6. Run clear ip bgp 172.16.1.2 soft in, then confirm LocPrf 150 with show ip bgp.
7. Save the config: write memory.

## Why these docs were checked

- data/raw/design_docs/DD-003_bgp_policy_design.md: mentions LUMEN, local preference, local-pref, local-preference, LON-DC01, LON-DC01-RTR01; old value still on line 93
- data/raw/design_docs/DD-006_hybrid_cloud_connectivity.md: mentions local-pref, local-preference, LON-DC01, LON-DC01-RTR01
- data/raw/runbooks/RB-001_bgp_flap_diagnosis.md: mentions LUMEN, LON-DC01-RTR01
