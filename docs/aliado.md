# Aliado: targeting assistant

Aliado is a separate page where a health inspector asks Claude (Anthropic API, Claude Opus 5.5) where to send
teams and asks follow-up questions, in English or Portuguese. It uses the same plans as the Targeting tab: monthly
or weekly, INLA or transformer, by state, under a visit budget. It reads only the public build (shifted positions,
predictions, no case counts) and only what was known on the planning day: the nowcast, reporting delays and the
alerts published by then. Claude answers using lookups (`top_localities`, `get_locality`, `find_municipality`,
`state_delays`) and highlights the localities it talks about on the map. Clicking a locality on the map opens its
rank and risk factors, one bar per input. The risk-factor files are private and git-ignored.

![Aliado when it opens: question bar, suggested questions, and the week's target list on the map](img/aliado_open.png)

![Aliado answering a question: the answer on the left, the localities it discusses highlighted on the map](img/aliado_answer.png)

- **Local:** `zsh app/assistant/start.sh` (API key from the macOS Keychain; serves on 127.0.0.1 only). Setup,
  files and privacy notes: [app/assistant/README.md](../app/assistant/README.md).
- **Hosted:** a password-protected copy on Fly.io (`app/assistant_hosted/`; redeploy with
  `zsh app/assistant_hosted/deploy.sh`). Each browser keeps its discussions private, encrypted with a key that only
  that browser holds. There is a daily question cap.
