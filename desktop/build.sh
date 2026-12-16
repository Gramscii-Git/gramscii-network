#!/bin/sh
# Run from the repository after uv build. The wheel goes into each desktop archive.
set -eu
out=$(cd "$1" && pwd)
version=$(sed -n 's/^VERSION=//p' install.sh)
wheel="$out/gramscii_network-$version-py3-none-any.whl"
test -f "$wheel"
stage=$(mktemp -d)
linux="$stage/Gramscii-Network"
mkdir -p "$linux"
cp "$wheel" install.sh desktop/Gramscii-Network.sh LICENSE "$linux/"
tar -czf "$out/Gramscii-Network-$version-Linux.tar.gz" -C "$stage" Gramscii-Network
app="$stage/Gramscii Network.app"
contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources/en.lproj"
cp "$wheel" install.sh LICENSE "$contents/Resources/"
cp desktop/Localizable.strings "$contents/Resources/en.lproj/"
swiftc -O -module-cache-path "$stage/modules" desktop/main.swift -o "$contents/MacOS/Gramscii Network"
cat > "$contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>Gramscii Network</string>
<key>CFBundleIdentifier</key><string>com.gramscii.network.studio</string>
<key>CFBundleName</key><string>Gramscii Network</string>
<key>CFBundleVersion</key><string>$version</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>NSLocalNetworkUsageDescription</key><string>$(plutil -extract privacy raw desktop/Localizable.strings)</string>
</dict></plist>
PLIST
plutil -lint "$contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
ditto -c -k --keepParent "$app" "$out/Gramscii-Network-$version-macOS-$(uname -m).zip"
