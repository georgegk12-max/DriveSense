
#pragma once

#include <Arduino.h>

#include "telemetry.h"

namespace Display {

    bool begin();

    void drawStartup(float progress);

    void drawSystemCheck(
        bool storageReady,
        bool bluetoothReady,
        bool vehicleReady
    );

    void drawTelemetry(
        const Telemetry& telemetry,
        bool recording,
        bool connected
    );

    void drawAlert(
        const char* title,
        const char* message,
        const char* action
    );

}
