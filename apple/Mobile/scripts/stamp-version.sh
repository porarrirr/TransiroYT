#!/bin/bash
set -eu

STAMP_KEY="${PROJECT_NAME:-app}"
STAMP_FILE="${OBJROOT}/${STAMP_KEY}_build_version.txt"
NOW_EPOCH=$(date +%s)
USE_EXISTING=0

if [ -f "$STAMP_FILE" ]; then
  FILE_MTIME=$(stat -f %m "$STAMP_FILE" 2>/dev/null || echo 0)
  AGE=$((NOW_EPOCH - FILE_MTIME))
  if [ "$AGE" -ge 0 ] && [ "$AGE" -lt 600 ]; then
    USE_EXISTING=1
  fi
fi

if [ "$USE_EXISTING" -eq 1 ]; then
  AUTO_VERSION=$(cat "$STAMP_FILE")
else
  if [ -n "${BUILD_VERSION_TIMESTAMP:-}" ]; then
    CLEAN_TS=$(printf '%s' "$BUILD_VERSION_TIMESTAMP" | tr -cd '0-9')
    if [ "${#CLEAN_TS}" -ge 14 ]; then
      DATE_PART="${CLEAN_TS:0:8}"
      TIME_RAW="${CLEAN_TS:8:6}"
    else
      read -r DATE_PART TIME_RAW <<< "$(TZ=Asia/Tokyo date +"%Y%m%d %H%M%S")"
    fi
  else
    read -r DATE_PART TIME_RAW <<< "$(TZ=Asia/Tokyo date +"%Y%m%d %H%M%S")"
  fi
  TIME_PART=$((10#$TIME_RAW))
  AUTO_VERSION="${DATE_PART}.${TIME_PART}"
  mkdir -p "$(dirname "$STAMP_FILE")"
  TMP_FILE="${STAMP_FILE}.$$"
  printf '%s' "$AUTO_VERSION" > "$TMP_FILE"
  if ln "$TMP_FILE" "$STAMP_FILE" 2>/dev/null; then
    rm -f "$TMP_FILE"
  else
    rm -f "$TMP_FILE"
    if [ -f "$STAMP_FILE" ]; then
      AUTO_VERSION=$(cat "$STAMP_FILE")
    fi
  fi
fi

PLIST="${TARGET_BUILD_DIR}/${INFOPLIST_PATH}"
if [ -f "$PLIST" ]; then
  if [ "${MARKETING_VERSION:-}" = "${DEFAULT_MARKETING_VERSION:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $AUTO_VERSION" "$PLIST" 2>/dev/null || \
      /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string $AUTO_VERSION" "$PLIST"
  fi
  if [ "${CURRENT_PROJECT_VERSION:-}" = "${DEFAULT_CURRENT_PROJECT_VERSION:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleVersion $AUTO_VERSION" "$PLIST" 2>/dev/null || \
      /usr/libexec/PlistBuddy -c "Add :CFBundleVersion string $AUTO_VERSION" "$PLIST"
  fi
fi
