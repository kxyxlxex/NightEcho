#!/usr/bin/env bash
# installs the android command-line tools, platform 35 and build tools into $ANDROID_HOME.
# sdkmanager shows the android sdk license; you must read and accept it yourself.
set -euo pipefail
ANDROID_HOME="${ANDROID_HOME:-$HOME/android-sdk}"
TOOLS_ZIP="commandlinetools-linux-11076708_latest.zip"
mkdir -p "$ANDROID_HOME/cmdline-tools"
if [ ! -x "$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager" ]; then
  tmp="$(mktemp -d)"
  curl -fsSL "https://dl.google.com/android/repository/$TOOLS_ZIP" -o "$tmp/tools.zip"
  unzip -q "$tmp/tools.zip" -d "$tmp"
  mv "$tmp/cmdline-tools" "$ANDROID_HOME/cmdline-tools/latest"
  rm -rf "$tmp"
fi
SDK="$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager"
"$SDK" --licenses
"$SDK" "platform-tools" "platforms;android-35" "build-tools;35.0.0"
echo "sdk.dir=$ANDROID_HOME" > "$(dirname "$0")/../app/local.properties"
echo "android sdk ready at $ANDROID_HOME"
