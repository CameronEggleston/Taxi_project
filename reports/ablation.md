# Ablation: what weather and events add

_Generated automatically; rerun the scripts to update._

## WAPE by feature set

|  | All days | Stormy days | Other days | Event days |
|---|---|---|---|---|
| 4-week average (baseline) | 18.4% | 21.8% | 17.7% | 21.0% |
| Lags + calendar | 17.8% | 21.6% | 17.1% | 18.7% |
| + events | 17.7% | 21.5% | 17.0% | 18.6% |
| + weather forecast | 18.0% | 22.4% | 17.1% | 18.3% |
| + actual weather (upper bound) | 17.9% | 21.6% | 17.3% | 19.1% |

## Days per segment

- All days: 60
- Stormy days: 9
- Other days: 51
- Event days: 1
