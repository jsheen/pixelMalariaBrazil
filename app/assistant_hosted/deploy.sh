#!/bin/zsh
# Deploy Aliado to Fly.io. Assembles a staging folder OUTSIDE the repo (it holds private files), then deploys it.
#
#   zsh app/assistant_hosted/deploy.sh            # first time: creates the app, volume and secrets, then deploys
#   zsh app/assistant_hosted/deploy.sh            # later: redeploys code and data (secrets and discussions are kept)
#
# Settings: ALIADO_APP (app name, default saved in ~/.aliado_fly_app), ALIADO_REGION (default iad)
set -e
cd "${0:A:h}/../.."
REPO=$PWD
STAGE=~/pixelMalariaBrazil_hosted_build
SITE=~/pixelMalariaBrazil_public_site
APPF=~/.aliado_fly_app
APP_NAME="${ALIADO_APP:-$(cat $APPF 2>/dev/null || echo aliado-$(openssl rand -hex 3))}"
REGION="${ALIADO_REGION:-iad}"

echo "Staging in $STAGE ..."
rm -rf $STAGE && mkdir -p $STAGE/app/assistant $STAGE/app/assistant_hosted $STAGE/app/vendor $STAGE/app/data/weekly $STAGE/public_site
cp app/assistant/{server.py,data.py,assistant.html} $STAGE/app/assistant/
cp app/assistant_hosted/hosted.py $STAGE/app/assistant_hosted/
cp app/vendor/leaflet.{js,css} $STAGE/app/vendor/
for f in realtime_parts_mining.js realtime_parts_dl_mining.js; do   # the private risk-factor files (the user chose to include them)
  cp app/data/$f $STAGE/app/data/ && cp app/data/weekly/$f $STAGE/app/data/weekly/
done
cp -R $SITE/{index.html,weekly.html,vendor,data} $STAGE/public_site/
cp app/assistant_hosted/Dockerfile $STAGE/
sed -e "s/APP_NAME/$APP_NAME/" -e "s/REGION/$REGION/" app/assistant_hosted/fly.toml.template > $STAGE/fly.toml
printf '*.DS_Store\n**/__pycache__\n' > $STAGE/.dockerignore
du -sh $STAGE

cd $STAGE
fly status -a $APP_NAME >/dev/null 2>&1 || { echo "Creating app $APP_NAME ..."; fly apps create $APP_NAME --org personal; }
echo $APP_NAME > $APPF
fly volumes list -a $APP_NAME 2>/dev/null | grep -q aliado_disc || fly volumes create aliado_disc -a $APP_NAME -r $REGION -s 1 -y
if ! fly secrets list -a $APP_NAME 2>/dev/null | grep -q ASSISTANT_PASSWORD; then
  KEY="$(security find-generic-password -a "$USER" -s malaria-assistant-anthropic -w)"
  PW="$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-16)"
  printf 'ANTHROPIC_API_KEY=%s\nASSISTANT_PASSWORD=%s\n' "$KEY" "$PW" | fly secrets import -a $APP_NAME --stage
  security add-generic-password -U -a "$USER" -s aliado-hosted-password -w "$PW"
  echo "Password saved in the Keychain (service aliado-hosted-password)."
fi
if ! fly secrets list -a $APP_NAME 2>/dev/null | grep -q ASSISTANT_ADMIN_TOKEN; then   # for the owner's /usage summary
  TOK="$(openssl rand -hex 16)"
  printf 'ASSISTANT_ADMIN_TOKEN=%s\n' "$TOK" | fly secrets import -a $APP_NAME --stage
  security add-generic-password -U -a "$USER" -s aliado-hosted-admin -w "$TOK"
  echo "Usage-summary key saved in the Keychain (service aliado-hosted-admin)."
fi
fly deploy -a $APP_NAME --ha=false
echo "Live at https://$APP_NAME.fly.dev  (any name + the password: security find-generic-password -s aliado-hosted-password -w)"
