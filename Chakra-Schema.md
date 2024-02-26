| Field Name        | Type              | Field Number |
|-------------------|-------------------|--------------|
| id                | uint64            | 1            |
| name              | string            | 2            |
| type              | NodeType          | 3            |
| ctrl_deps         | repeated uint64   | 4            |
| data_deps         | repeated uint64   | 5            |
| start_time_micros | uint64            | 6            |
| duration_micros   | uint64            | 7            |
| inputs            | IOInfo            | 8            |
| outputs           | IOInfo            | 9            |
| attr              | repeated AttributeProto | 10       |
