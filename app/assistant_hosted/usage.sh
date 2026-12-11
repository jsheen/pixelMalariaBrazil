#!/bin/zsh
# How much the hosted Aliado is used: names, page opens and questions (today, last 7 days, overall).
#   zsh app/assistant_hosted/usage.sh
# Uses the password and the usage key from the Keychain; wakes the site if it is asleep (~15 s).
APP_NAME="$(cat ~/.aliado_fly_app)"
PW="$(security find-generic-password -a "$USER" -s aliado-hosted-password -w)"
TOK="$(security find-generic-password -a "$USER" -s aliado-hosted-admin -w)"
for i in {1..20}; do
  out="$(curl -s -w '\n%{http_code}' -u "owner:$PW" "https://$APP_NAME.fly.dev/usage?key=$TOK" --max-time 30)"
  [[ "${out##*$'\n'}" == 200 ]] && { print -r -- "${out%$'\n'*}"; exit 0; }
  sleep 3
done
echo "Couldn't reach https://$APP_NAME.fly.dev/usage"; exit 1
