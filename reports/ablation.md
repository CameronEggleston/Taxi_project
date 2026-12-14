# Ablation: what weather and events add

_Generated automatically; rerun the scripts to update._

## WAPE by feature set

|  | All days | Stormy days | Other days | Event days |
|---|---|---|---|---|
| 4-week average (baseline) | 18.4% | 21.8% | 17.7% | 21.0% |
| Lags + calendar | 17.8% | 21.6% | 17.1% | 18.7% |
| + events | 17.7% | 21.6% | 17.0% | 18.7% |
| + weather forecast | 18.0% | 22.2% | 17.2% | 18.4% |
| + actual weather (upper bound) | 17.9% | 21.6% | 17.2% | 19.0% |

## Days per segment

- All days: 60
- Stormy days: 9
- Other days: 51
- Event days: 1
