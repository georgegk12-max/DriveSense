
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>

#include "config.h"
#include "display.h"
#include "telemetry.h"

namespace {

    Adafruit_SSD1306 oled(
        Config::OLED_WIDTH,
        Config::OLED_HEIGHT,
        &Wire,
        -1
    );

    bool initialized = false;

    constexpr float RPM_BAR_MAX = 6000.0f;

    constexpr uint32_t CORE_SENSOR_MAX_AGE_MS = 5000;

    constexpr uint32_t COOLANT_MAX_AGE_MS = 10000;

    void centerText(
        const char* text,
        int y,
        uint8_t size
    ) {

        int16_t x1, y1;
        uint16_t width, height;

        oled.setTextSize(size);

        oled.getTextBounds(
            text, 0, y,
            &x1, &y1,
            &width, &height
        );

        int x =
            (Config::OLED_WIDTH - width) / 2;

        oled.setCursor(
            x < 0 ? 0 : x,
            y
        );

        oled.print(text);
    }

    void rightText(
        const char* text,
        int right,
        int y,
        uint8_t size
    ) {

        int16_t x1, y1;
        uint16_t width, height;

        oled.setTextSize(size);

        oled.getTextBounds(
            text, 0, y,
            &x1, &y1,
            &width, &height
        );

        int x = right - width;

        oled.setCursor(
            x < 0 ? 0 : x,
            y
        );

        oled.print(text);
    }

    const char* sourceLabel(DataSource source) {

        switch (source) {

            case DataSource::Simulation:
                return "SIM";

            case DataSource::Emulator:
                return "EMU";

            case DataSource::Vehicle:
                return "OBD";

            default:
                return "UNK";
        }
    }

    bool readingAvailable(
        const SensorReading& reading,
        uint32_t now,
        uint32_t maxAge
    ) {

        return reading.isFresh(
            now,
            maxAge
        );
    }

    const char* missingLabel(
        const SensorReading& reading,
        uint32_t now,
        uint32_t maxAge
    ) {

        if (reading.status == SensorStatus::Stale) {

            return "OLD";
        }

        if (reading.isValid() &&
            !reading.isFresh(now, maxAge)) {

            return "OLD";
        }

        return "--";
    }

    void drawHeader(
        DataSource source,
        bool recording,
        bool connected
    ) {

        oled.setTextSize(1);

        oled.setCursor(0, 3);
        oled.print("DriveSense");

        oled.setCursor(66, 3);
        oled.print(sourceLabel(source));

        // Filled circle: connected.
        // Empty circle: disconnected.

        if (connected) {

            oled.fillCircle(
                91, 6, 2,
                SSD1306_WHITE
            );

        } else {

            oled.drawCircle(
                91, 6, 2,
                SSD1306_WHITE
            );
        }

        oled.setCursor(104, 3);

        oled.print(
            recording ? "REC" : "---"
        );

        oled.drawFastHLine(
            0, 14,
            Config::OLED_WIDTH,
            SSD1306_WHITE
        );
    }

    void drawSpeed(
        const SensorReading& speed,
        uint32_t now
    ) {

        char buffer[12];

        bool available =
            readingAvailable(
                speed,
                now,
                CORE_SENSOR_MAX_AGE_MS
            ) &&
            speed.value >= 0.0f &&
            speed.value <= 999.0f;

        oled.setTextSize(1);
        oled.setCursor(0, 18);
        oled.print("SPEED MPH");

        if (available) {

            snprintf(
                buffer,
                sizeof(buffer),
                "%.0f",
                speed.value
            );

        } else {

            snprintf(
                buffer,
                sizeof(buffer),
                "%s",
                missingLabel(
                    speed,
                    now,
                    CORE_SENSOR_MAX_AGE_MS
                )
            );
        }

        oled.setTextSize(2);
        oled.setCursor(0, 28);
        oled.print(buffer);
    }

    void drawRPM(
        const SensorReading& rpm,
        uint32_t now
    ) {

        char buffer[12];

        bool available =
            readingAvailable(
                rpm,
                now,
                CORE_SENSOR_MAX_AGE_MS
            ) &&
            rpm.value >= 0.0f &&
            rpm.value <= 99999.0f;

        rightText(
            "ENGINE RPM",
            128,
            18,
            1
        );

        if (available) {

            snprintf(
                buffer,
                sizeof(buffer),
                "%.0f",
                rpm.value
            );

        } else {

            snprintf(
                buffer,
                sizeof(buffer),
                "%s",
                missingLabel(
                    rpm,
                    now,
                    CORE_SENSOR_MAX_AGE_MS
                )
            );
        }

        rightText(
            buffer,
            128,
            28,
            2
        );
    }

    void drawRPMBar(
        const SensorReading& rpm,
        uint32_t now
    ) {

        constexpr int BAR_X = 0;
        constexpr int BAR_Y = 45;
        constexpr int BAR_WIDTH = 128;
        constexpr int BAR_HEIGHT = 6;

        oled.drawRect(
            BAR_X,
            BAR_Y,
            BAR_WIDTH,
            BAR_HEIGHT,
            SSD1306_WHITE
        );

        if (!readingAvailable(
                rpm,
                now,
                CORE_SENSOR_MAX_AGE_MS
            ) ||
            rpm.value < 0.0f ||
            rpm.value > 99999.0f) {

            return;
        }

        float fraction = constrain(
            rpm.value / RPM_BAR_MAX,
            0.0f,
            1.0f
        );

        int filledWidth =
            static_cast<int>(
                fraction * (BAR_WIDTH - 2)
            );

        if (filledWidth > 0) {

            oled.fillRect(
                BAR_X + 1,
                BAR_Y + 1,
                filledWidth,
                BAR_HEIGHT - 2,
                SSD1306_WHITE
            );
        }

        // Reference marks at 25%, 50% and 75%.

        for (int i = 1; i < 4; i++) {

            int markerX =
                BAR_X + (BAR_WIDTH * i) / 4;

            bool insideFill =
                markerX < BAR_X + 1 + filledWidth;

            oled.drawFastVLine(
                markerX,
                BAR_Y + 1,
                BAR_HEIGHT - 2,
                insideFill
                    ? SSD1306_BLACK
                    : SSD1306_WHITE
            );
        }
    }

    void drawCoolant(
        const SensorReading& coolant,
        uint32_t now
    ) {

        char buffer[16];

        if (readingAvailable(
                coolant,
                now,
                COOLANT_MAX_AGE_MS
            ) &&
            coolant.value >= -999.0f &&
            coolant.value <= 999.0f) {

            snprintf(
                buffer,
                sizeof(buffer),
                "T:%.0fF",
                coolant.value
            );

        } else {

            snprintf(
                buffer,
                sizeof(buffer),
                "T:%s",
                missingLabel(
                    coolant,
                    now,
                    COOLANT_MAX_AGE_MS
                )
            );
        }

        oled.setTextSize(1);
        oled.setCursor(0, 56);
        oled.print(buffer);
    }

    void drawVoltage(
        const SensorReading& voltage,
        uint32_t now
    ) {

        char buffer[16];

        if (readingAvailable(
                voltage,
                now,
                CORE_SENSOR_MAX_AGE_MS
            ) &&
            voltage.value >= 0.0f &&
            voltage.value <= 60.0f) {

            snprintf(
                buffer,
                sizeof(buffer),
                "V:%.1fV",
                voltage.value
            );

        } else {

            snprintf(
                buffer,
                sizeof(buffer),
                "V:%s",
                missingLabel(
                    voltage,
                    now,
                    CORE_SENSOR_MAX_AGE_MS
                )
            );
        }

        rightText(
            buffer,
            128,
            56,
            1
        );
    }

}

namespace Display {

    bool begin() {

        Wire.begin(
            Config::OLED_SDA,
            Config::OLED_SCL
        );

        Wire.setClock(
            Config::I2C_FREQUENCY
        );

        Wire.beginTransmission(
            Config::OLED_ADDRESS
        );

        if (Wire.endTransmission() != 0) {

            return false;
        }

        initialized = oled.begin(
            SSD1306_SWITCHCAPVCC,
            Config::OLED_ADDRESS,
            true,
            false
        );

        if (!initialized) {

            return false;
        }

        oled.clearDisplay();

        oled.setTextColor(
            SSD1306_WHITE
        );

        oled.setTextWrap(false);

        oled.display();

        return true;
    }

    void drawStartup(float progress) {

        if (!initialized) return;

        progress = constrain(
            progress,
            0.0f,
            1.0f
        );

        oled.clearDisplay();

        oled.setTextColor(
            SSD1306_WHITE
        );

        const int cx = 64;
        const int cy = 28;
        const int radius = 24;

        // Speedometer arc.

        for (int degree = 180;
             degree <= 360;
             degree++) {

            float angle =
                degree * PI / 180.0f;

            int x =
                cx + radius * cos(angle);

            int y =
                cy + radius * sin(angle);

            oled.drawPixel(
                x,
                y,
                SSD1306_WHITE
            );
        }

        // Speedometer tick marks.

        for (int i = 0; i <= 8; i++) {

            float angle =
                (180 + i * 22.5f) *
                PI / 180.0f;

            oled.drawLine(
                cx + 19 * cos(angle),
                cy + 19 * sin(angle),
                cx + 24 * cos(angle),
                cy + 24 * sin(angle),
                SSD1306_WHITE
            );
        }

        // Animated needle sweep.

        float sweep = progress < 0.5f
            ? progress * 2.0f
            : (1.0f - progress) * 2.0f;

        float angle =
            (180 + sweep * 180) *
            PI / 180.0f;

        oled.drawLine(
            cx,
            cy,
            cx + 18 * cos(angle),
            cy + 18 * sin(angle),
            SSD1306_WHITE
        );

        oled.fillCircle(
            cx,
            cy,
            2,
            SSD1306_WHITE
        );

        // Product branding.

        centerText(
            "DriveSense",
            35,
            2
        );

        centerText(
            "AUTOMOTIVE",
            51,
            1
        );

        // Startup progress bar.

        oled.drawRect(
            14, 60,
            100, 4,
            SSD1306_WHITE
        );

        oled.fillRect(
            15, 61,
            static_cast<int>(98 * progress),
            2,
            SSD1306_WHITE
        );

        oled.display();
    }

    void drawSystemCheck(
        bool storageReady,
        bool bluetoothReady,
        bool vehicleReady
    ) {

        if (!initialized) return;

        oled.clearDisplay();

        oled.setTextColor(
            SSD1306_WHITE
        );

        centerText(
            "SYSTEM CHECK",
            3,
            1
        );

        oled.drawFastHLine(
            0, 14,
            128,
            SSD1306_WHITE
        );

        oled.setTextSize(1);

        oled.setCursor(0, 20);
        oled.print("SD STORAGE:");

        oled.setCursor(98, 20);
        oled.print(
            storageReady ? "OK" : "--"
        );

        oled.setCursor(0, 34);
        oled.print("BLUETOOTH:");

        oled.setCursor(98, 34);
        oled.print(
            bluetoothReady ? "OK" : "--"
        );

        oled.setCursor(0, 48);
        oled.print("OBD-II:");

        oled.setCursor(98, 48);
        oled.print(
            vehicleReady ? "OK" : "--"
        );

        oled.display();
    }

    void drawTelemetry(
        const Telemetry& telemetry,
        bool recording,
        bool connected
    ) {

        if (!initialized) return;

        uint32_t now = millis();

        oled.clearDisplay();

        oled.setTextColor(
            SSD1306_WHITE
        );

        drawHeader(
            telemetry.source,
            recording,
            connected
        );

        drawSpeed(
            telemetry.speedMph,
            now
        );

        drawRPM(
            telemetry.engineRpm,
            now
        );

        drawRPMBar(
            telemetry.engineRpm,
            now
        );

        drawCoolant(
            telemetry.coolantTempF,
            now
        );

        drawVoltage(
            telemetry.adapterVoltage,
            now
        );

        // Transfer the completed frame to the OLED.

        oled.display();
    }

    void drawAlert(
        const char* title,
        const char* message,
        const char* action
    ) {

        if (!initialized) return;

        oled.clearDisplay();

        oled.fillRect(
            0, 0,
            128, 15,
            SSD1306_WHITE
        );

        oled.setTextColor(
            SSD1306_BLACK
        );

        centerText(
            title,
            4,
            1
        );

        oled.setTextColor(
            SSD1306_WHITE
        );

        centerText(
            message,
            26,
            1
        );

        centerText(
            action,
            48,
            1
        );

        oled.display();
    }

}
