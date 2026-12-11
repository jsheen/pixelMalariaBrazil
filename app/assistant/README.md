# Aliado: targeting assistant (private, local)

A separate dark-mode page where a health inspector asks Claude where to target and follows up. Past discussions
are on the left, the question bar is in the middle, and the map with the target list is on the right.
It reads only the public site's build (`~/pixelMalariaBrazil_public_site/data`, from `app/build_public.py`; set
`ASSISTANT_DATA` to point elsewhere): shifted positions, predictions, no case counts, no mining per locality.
It leaves `app/index.html` as it is.

```
pip install anthropic          # needs a recent SDK (server-side fallbacks); with Anaconda also: pip install -U brotli
security add-generic-password -U -a "$USER" -s malaria-assistant-anthropic -w    # once: saves the API key in the Keychain
zsh app/assistant/start.sh     # starts the server with that key and opens http://127.0.0.1:8765
```

- `data.py` gives the same numbers as the Targeting tab: real time on the planning day (the 10th; weekly, the Monday)
  with the nowcast, hurdle-NB expected cases, and ranks by period and state, for the monthly and weekly runs (the
  Monthly/Weekly switch). The assistant only sees what was known on the planning day: no later periods, no observed
  cases, no 2024 scores, alerts published by then, and the nowcast's completeness from the previous year. Its lookups
  are `top_localities`, `get_locality`, `find_municipality` and `state_delays`, and it chooses the map's highlights
  with `show_on_map`.
- Risk factors, one bar per input as known on the planning day, come from private files in `app/data/` (git-ignored):
  `realtime_parts_mining.js` (INLA, `realtime_parts_zinb2_nb.R`), `weekly/realtime_parts_mining.js`
  (`realtime_parts_weekly_zinb2_nb.R`) and `realtime_parts_dl_mining.js` (transformer, `explain_realtime_dl.py`, run in
  the `malaria-dl` env). The scripts run the original real-time scripts' calculations unchanged. Without these files
  the panel falls back to one combined bar. The weekly transformer needs the cluster
  (`cluster/assistant/explain_realtime_dl_weekly.sh`, then `explain_realtime_dl.py --weekly --from-npz <file>`).
  The own-cases bar can be turned back into case counts, so these files stay private.
- `server.py` runs the tool loop with the Anthropic Messages API (Claude Opus 5.5, effort medium, server-side refusal
  fallback). It sends the page settings (model, month, state, visits) with each question. It listens on 127.0.0.1 only.
- Discussions are saved in `app/data/assistant_discussions/`, which is git-ignored with the rest of `app/data/`.
- Environment variables: `ASSISTANT_MODEL` (e.g. `claude-sonnet-5-5` for a cheaper model), `ASSISTANT_EFFORT`, and
  `ASSISTANT_PORT`.

Privacy: questions, public outputs and the risk-factor multipliers above go to the Anthropic API. Discussions saved before the switch to public
data (in `app/data/assistant_discussions/`) may hold private numbers: delete them.

## Weekly transformer risk factors (cluster)

Done 2026-12-11 (job 1524508): the weekly transformer now shows one bar per input, like the other three runs. Check
line: |log expected difference| median 0.0070, 99th pct 0.0347 (GPU rounding; small next to the bars). Its breakdown
on the real-time inputs needs the weekly panel (1.7 GB), too big for an 8 GB laptop, so to redo it run on the cluster:

1. `squeue -u jsheen` on the cluster: no running job may be reading the files copied in step 2.
2. From the laptop, copy the script, the job, the dl/ modules it imports and the weekly real-time inputs (~150 MB):
   ```
   rsync -avR app/assistant/explain_realtime_dl.py cluster/assistant/explain_realtime_dl_weekly.sh jsheen@login.rc.fas.harvard.edu:pixelMalariaBrazil/
   rsync -avuR dl/explain_holdout.py dl/predict_realtime.py dl/model.py dl/train.py dl/neighbours/predict_realtime_nb.py jsheen@login.rc.fas.harvard.edu:pixelMalariaBrazil/
   rsync -av ~/pixelMalariaBrazil_secrets/realtime_weekly/{transformer_cases_2024.csv.gz,transformer_layers_2024.csv.gz,transformer_defo_2024.csv.gz,mining_realtime_2024.csv.gz,mining_realtime_lookback_2024.csv.gz,neighbour_features_realtime_2024_4wk.npz,entered_share_2024.csv} jsheen@login.rc.fas.harvard.edu:pixelMalariaBrazil_secrets/realtime_weekly/
   ```
3. On the cluster: `cd ~/pixelMalariaBrazil && mkdir -p logs && sbatch cluster/assistant/explain_realtime_dl_weekly.sh`
   (uses the run's own panel at its saved cluster path; check `logs/explain_rt_dlw_<job>.out` for the line comparing
   the base predictions with `realtime_2024/All_predictions.csv.gz`: the difference should be ~0).
4. Back on the laptop:
   ```
   rsync -av jsheen@login.rc.fas.harvard.edu:pixelMalariaBrazil_secrets/realtime_weekly/explain_realtime_dl_weekly.npz ~/pixelMalariaBrazil_secrets/realtime_weekly/
   /opt/anaconda3/envs/malaria-dl/bin/python app/assistant/explain_realtime_dl.py --weekly --run x \
       --from-npz ~/pixelMalariaBrazil_secrets/realtime_weekly/explain_realtime_dl_weekly.npz
   ```
   This writes `app/data/weekly/realtime_parts_dl_mining.js`; restart the server and the weekly transformer panel
   shows one bar per input group. The monthly version of this round trip was checked to give a byte-identical file.
