// Copy this file to secrets.h and change every value. Never commit secrets.h.
#pragma once

const char *WIFI_NAME = "DenGiaoThong";
const char *WIFI_PASS = "change-me";   // At least 8 characters
const char *DEVICE_KEY = "change-me";  // Same as device_key in backend/data/config.json

// Optional: a 2.4 GHz network shared with the laptop, for example a phone hotspot.
// Leave the name empty to use only the board's own Wi-Fi.
const char *SHARED_WIFI_NAME = "";
const char *SHARED_WIFI_PASS = "";
