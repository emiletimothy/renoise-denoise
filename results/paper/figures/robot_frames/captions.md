# robot_frames figure captions

### `longchunk_lift_seed100019.jpg`
- setting: longchunk lift, seed 100019, d=21
- outcomes: replan (s = 1): lift@50; s = 0.2: lift@51; keep old plan (s = 0): lift@77
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/longchunk_lift_seed100019.jpg}
\caption{Lift/PushT robot task; at step $d$ the cube is teleported a few cm during the approach (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update.}}
\label{fig:longchunk_lift_seed100019}
\end{figure*}
```

### `longchunk_lift_seed100000.jpg`
- setting: longchunk lift, seed 100000, d=19
- outcomes: no disturbance: lift@44; keep old plan (s = 0): lift@88; s = 0.2: lift@86; s = 0.4: lift@86; s = 0.6: lift@86; s = 0.8: lift@86; replan (s = 1): lift@86
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/longchunk_lift_seed100000.jpg}
\caption{Lift/PushT robot task; at step $d$ the cube is teleported a few cm during the approach (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update.}}
\label{fig:longchunk_lift_seed100000}
\end{figure*}
```

### `longchunk_pusht_seed100000.jpg`
- setting: longchunk pusht, seed 100000, d=66
- outcomes: no disturbance: fail cov 0.99; keep old plan (s = 0): step 212; s = 0.2: fail cov 0.99; s = 0.4: fail cov 0.99; s = 0.6: step 198; s = 0.8: step 252; replan (s = 1): step 197
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/longchunk_pusht_seed100000.jpg}
\caption{Lift/PushT robot task; at step $d$ the T-block is teleported 100 px (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update.}}
\label{fig:longchunk_pusht_seed100000}
\end{figure*}
```

### `budget_lift_seed100000_b7.jpg`
- setting: budget lift, seed 100000, budget B=7, d=19
- outcomes: vanilla (unconstrained): lift@107; replan (s = 1): lift@96; s = 0.8: lift@83; s = 0.6: lift@88; s = 0.4: lift@94; s = 0.2: done, no lift
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/budget_lift_seed100000_b7.jpg}
\caption{Lift/PushT robot task; at step $d$ the cube is teleported a few cm during the approach (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update; all arms use the same per-step compute budget $B=7$.}}
\label{fig:budget_lift_seed100000_b7}
\end{figure*}
```

### `budget_lift_seed100000_b10.jpg`
- setting: budget lift, seed 100000, budget B=10, d=19
- outcomes: vanilla (unconstrained): lift@107; replan (s = 1): done, no lift; s = 0.8: lift@117; s = 0.6: lift@97; s = 0.4: lift@48; s = 0.2: done, no lift
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/budget_lift_seed100000_b10.jpg}
\caption{Lift/PushT robot task; at step $d$ the cube is teleported a few cm during the approach (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update; all arms use the same per-step compute budget $B=10$.}}
\label{fig:budget_lift_seed100000_b10}
\end{figure*}
```

### `budget_lift_seed100000_b20.jpg`
- setting: budget lift, seed 100000, budget B=20, d=19
- outcomes: vanilla (unconstrained): lift@107; replan (s = 1): done, no lift; s = 0.8: lift@46; s = 0.6: done, no lift; s = 0.4: done, no lift; s = 0.2: ok
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/budget_lift_seed100000_b20.jpg}
\caption{Lift/PushT robot task; at step $d$ the cube is teleported a few cm during the approach (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update; all arms use the same per-step compute budget $B=20$.}}
\label{fig:budget_lift_seed100000_b20}
\end{figure*}
```

### `budget_pusht_seed100000_b7.jpg`
- setting: budget pusht, seed 100000, budget B=7, d=66
- outcomes: vanilla (unconstrained): fail cov 1.00; replan (s = 1): step 283; s = 0.8: fail cov 0.99; s = 0.6: fail cov 0.29; s = 0.4: fail cov 0.23; s = 0.2: fail cov 0.93
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/budget_pusht_seed100000_b7.jpg}
\caption{Lift/PushT robot task; at step $d$ the T-block is teleported 100 px (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update; all arms use the same per-step compute budget $B=7$.}}
\label{fig:budget_pusht_seed100000_b7}
\end{figure*}
```

### `budget_pusht_seed100000_b10.jpg`
- setting: budget pusht, seed 100000, budget B=10, d=66
- outcomes: vanilla (unconstrained): fail cov 1.00; replan (s = 1): step 150; s = 0.8: step 237; s = 0.6: fail cov 0.22; s = 0.4: step 274; s = 0.2: fail cov 0.93
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/budget_pusht_seed100000_b10.jpg}
\caption{Lift/PushT robot task; at step $d$ the T-block is teleported 100 px (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update; all arms use the same per-step compute budget $B=10$.}}
\label{fig:budget_pusht_seed100000_b10}
\end{figure*}
```

### `budget_pusht_seed100000_b20.jpg`
- setting: budget pusht, seed 100000, budget B=20, d=66
- outcomes: vanilla (unconstrained): fail cov 1.00; replan (s = 1): step 240; s = 0.8: fail cov 0.96; s = 0.6: step 220; s = 0.4: step 292; s = 0.2: step 217
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/robot_frames/budget_pusht_seed100000_b20.jpg}
\caption{Lift/PushT robot task; at step $d$ the T-block is teleported 100 px (a goal change). Rows: arm behaviours at renoising strength $s$ ($s{=}1$ is a fresh replan). Columns: env steps relative to the change; the red box marks the first post-change replan/update; all arms use the same per-step compute budget $B=20$.}}
\label{fig:budget_pusht_seed100000_b20}
\end{figure*}
```
