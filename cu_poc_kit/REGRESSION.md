# Regression check: original v13 vs fixed (offline simulator, seeds 1-2)

| Scenario | Seed | Captured (orig / fixed) | Breaches (orig / fixed) | Diverted (orig / fixed) | False alerts (orig / fixed) |
|---|---|---|---|---|---|
| scenario_cu1_lite | 1 | 1 / 1 | 0 / 0 | 0 / 0 | 6 {'interceptor_1': 1, 'responsive_1': 5} / 2 {'responsive_1': 2} |
| scenario_cu1_lite | 2 | 1 / 1 | 0 / 0 | 0 / 0 | 5 {'interceptor_1': 1, 'responsive_1': 4} / 1 {'responsive_1': 1} |
| scenario_cu2_swarm | 1 | 2 / 2 | 0 / 0 | 0 / 0 | 2 {'interceptor_1': 1, 'None': 1} / 1 {'None': 1} |
| scenario_cu2_swarm | 2 | 2 / 2 | 0 / 0 | 0 / 0 | 2 {'interceptor_1': 2} / 0 {} |
| scenario_cu2_swarm_payload_lite | 1 | 1 / 1 | 0 / 0 | 0 / 0 | 0 {} / 0 {} |
| scenario_cu2_swarm_payload_lite | 2 | 1 / 1 | 0 / 0 | 0 / 0 | 0 {} / 0 {} |
| scenario_cu3_graduated | 1 | 1 / 1 | 0 / 0 | 1 / 1 | 0 {} / 0 {} |
| scenario_cu3_graduated | 2 | 1 / 1 | 0 / 0 | 1 / 1 | 0 {} / 0 {} |
| scenario_cu4_swarm_mission | 1 | 1 / 1 | 0 / 0 | 0 / 0 | 0 {} / 0 {} |
| scenario_cu4_swarm_mission | 2 | 1 / 1 | 0 / 0 | 0 / 0 | 0 {} / 0 {} |
| scenario_cu5_city_swarm | 1 | 1 / 1 | 0 / 0 | 0 / 0 | 1 {'interceptor_1': 1} / 0 {} |
| scenario_cu5_city_swarm | 2 | 1 / 1 | 0 / 0 | 0 / 0 | 0 {} / 0 {} |
