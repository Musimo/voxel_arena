┌─────────────────────────────────────────────────────────────────────┐
│                         DATA FLOW                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  CPU Memory                    GPU Memory                            │
│  ───────────                   ──────────                            │
│                                                                      │
│  planes: [[u32; 32]]  ──┬──►  planes_staging   ──►  planes_buffer   │
│  (128 bytes/plane)      │     (HOST_VISIBLE)       (DEVICE_LOCAL)   │
│                         │                                            │
│  zeros ────────────────►├──►  counters_staging ──►  counters_buffer │
│                         │                                            │
│  zeros ────────────────►└──►  area_sums_staging──►  area_sums_buffer│
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘