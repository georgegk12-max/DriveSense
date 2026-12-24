
#include <Arduino.h>
#include <NimBLEDevice.h>

#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>

#include "config.h"
#include "vehicle.h"
#include "elm327.h"

namespace {

    NimBLEServer* server = nullptr;
    NimBLECharacteristic* notifyCharacteristic = nullptr;

    QueueHandle_t commandQueue = nullptr;

    struct QueuedCommand {
        char data[Config::MAX_COMMAND_LENGTH + 1];
    };

    char incomingBuffer[Config::MAX_COMMAND_LENGTH + 1];

    size_t incomingLength = 0;
    bool incomingOverflow = false;

    bool previouslyConnected = false;

    String pendingResponse;

    size_t responseOffset = 0;
    uint32_t nextFragmentTime = 0;

    bool responsePending = false;

    uint32_t lastStatusTime = 0;

    bool automaticStatus = false;
    bool bluetoothReady = false;

    void printHelp() {

        Serial.println();
        Serial.println("================================");
        Serial.println(" DRIVESENSE OBD EMULATOR");
        Serial.println("================================");
        Serial.println("0 : Clear active fault");
        Serial.println("1 : Engine overheating");
        Serial.println("2 : Low voltage");
        Serial.println("3 : High voltage");
        Serial.println("4 : Excessive RPM");
        Serial.println("5 : High engine load");
        Serial.println("6 : Lean fuel mixture");
        Serial.println("7 : Rich fuel mixture");
        Serial.println("8 : Low fuel pressure");
        Serial.println("9 : Sensor unavailable");
        Serial.println("m : Malformed response");
        Serial.println("t : Communication timeout");
        Serial.println("e : Start engine");
        Serial.println("s : Stop engine");
        Serial.println("i : Toggle ignition");
        Serial.println("r : Reset virtual vehicle");
        Serial.println("p : Print vehicle status");
        Serial.println("a : Toggle automatic status");
        Serial.println("h : Show help");
        Serial.println("================================");
        Serial.println();
    }

    void printStatus() {

        const Vehicle::VehicleState& v =
            Vehicle::getState();

        Serial.println();
        Serial.println("-------- VEHICLE STATUS --------");

        Serial.printf(
            "Bluetooth: %s\n",
            server && server->getConnectedCount() > 0
                ? "CONNECTED"
                : "DISCONNECTED"
        );

        Serial.printf(
            "Ignition: %s\n",
            v.ignitionOn ? "ON" : "OFF"
        );

        Serial.printf(
            "Engine: %s\n",
            v.engineRunning ? "RUNNING" : "STOPPED"
        );

        Serial.printf(
            "Fault: %s\n",
            Vehicle::getFaultName()
        );

        Serial.printf(
            "Speed: %.1f km/h | %.1f mph\n",
            v.speedKph,
            v.speedKph * 0.621371f
        );

        Serial.printf(
            "RPM: %.0f\n",
            v.engineRpm
        );

        Serial.printf(
            "Coolant: %.1f C | %.1f F\n",
            v.coolantTempC,
            v.coolantTempC * 1.8f + 32.0f
        );

        Serial.printf(
            "Adapter voltage: %.2f V\n",
            v.adapterVoltage
        );

        Serial.printf(
            "ECU voltage: %.2f V\n",
            v.controlModuleVoltage
        );

        Serial.printf(
            "Engine load: %.1f %%\n",
            v.engineLoadPct
        );

        Serial.printf(
            "Fuel level: %.2f %%\n",
            v.fuelLevelPct
        );

        Serial.printf(
            "STFT: %.1f %%\n",
            v.shortTermFuelTrimPct
        );

        Serial.printf(
            "LTFT: %.1f %%\n",
            v.longTermFuelTrimPct
        );

        Serial.printf(
            "Fuel rail gauge: %.1f kPa\n",
            v.fuelRailGaugePressureKpa
        );

        Serial.printf(
            "Fuel rail absolute: %.1f kPa\n",
            v.fuelRailAbsolutePressureKpa
        );

        Serial.printf(
            "Odometer: %.2f km\n",
            v.odometerKm
        );

        Serial.printf(
            "Runtime: %lu seconds\n",
            (unsigned long)v.engineRuntimeSec
        );

        Serial.printf(
            "Commands: %lu\n",
            (unsigned long)ELM327::getCommandCount()
        );

        Serial.printf(
            "Errors: %lu\n",
            (unsigned long)ELM327::getErrorCount()
        );

        Serial.println("--------------------------------");
    }

    void queueIncomingCommand() {

        if (incomingOverflow) {

            incomingLength = 0;
            incomingOverflow = false;

            Serial.println("[BLE] Command overflow");

            return;
        }

        if (incomingLength == 0) {
            return;
        }

        incomingBuffer[incomingLength] = '\0';

        QueuedCommand command{};

        memcpy(
            command.data,
            incomingBuffer,
            incomingLength + 1
        );

        if (xQueueSend(
                commandQueue,
                &command,
                0
            ) != pdTRUE) {

            Serial.println("[BLE] Command queue full");
        }

        incomingLength = 0;
    }

    class WriteCallbacks :
        public NimBLECharacteristicCallbacks {

        void onWrite(
            NimBLECharacteristic* characteristic,
            NimBLEConnInfo& connInfo
        ) override {

            (void)connInfo;

            auto value = characteristic->getValue();

            for (size_t i = 0; i < value.size(); i++) {

                char c = static_cast<char>(value[i]);

                if (c == '\r' || c == '\n') {

                    queueIncomingCommand();

                    continue;
                }

                if (incomingOverflow) {
                    continue;
                }

                if (incomingLength >=
                    Config::MAX_COMMAND_LENGTH) {

                    incomingOverflow = true;

                    continue;
                }

                incomingBuffer[incomingLength++] = c;
            }
        }
    };

    class ServerCallbacks :
        public NimBLEServerCallbacks {

        void onConnect(
            NimBLEServer* connectedServer,
            NimBLEConnInfo& connInfo
        ) override {

            (void)connectedServer;
            (void)connInfo;

            Serial.println("[BLE] Client connected");
        }

        void onDisconnect(
            NimBLEServer* disconnectedServer,
            NimBLEConnInfo& connInfo,
            int reason
        ) override {

            (void)disconnectedServer;
            (void)connInfo;

            incomingLength = 0;
            incomingOverflow = false;

            Serial.printf(
                "[BLE] Client disconnected: %d\n",
                reason
            );
        }
    };

    WriteCallbacks writeCallbacks;
    ServerCallbacks serverCallbacks;

    bool initializeBluetooth() {

        commandQueue = xQueueCreate(
            8,
            sizeof(QueuedCommand)
        );

        if (commandQueue == nullptr) {

            Serial.println("[ERROR] Queue creation failed");

            return false;
        }

        NimBLEDevice::init(Config::DEVICE_NAME);

        server = NimBLEDevice::createServer();

        if (server == nullptr) {
            return false;
        }

        server->setCallbacks(
            &serverCallbacks,
            false
        );

        server->advertiseOnDisconnect(true);

        NimBLEService* service =
            server->createService(
                Config::SERVICE_UUID
            );

        if (service == nullptr) {
            return false;
        }

        NimBLECharacteristic* writeCharacteristic =
            service->createCharacteristic(
                Config::WRITE_UUID,
                NIMBLE_PROPERTY::WRITE |
                NIMBLE_PROPERTY::WRITE_NR
            );

        notifyCharacteristic =
            service->createCharacteristic(
                Config::NOTIFY_UUID,
                NIMBLE_PROPERTY::NOTIFY
            );

        if (writeCharacteristic == nullptr ||
            notifyCharacteristic == nullptr) {

            return false;
        }

        writeCharacteristic->setCallbacks(
            &writeCallbacks
        );

        service->start();

        NimBLEAdvertising* advertising =
            NimBLEDevice::getAdvertising();

        if (advertising == nullptr) {
            return false;
        }

        advertising->addServiceUUID(
            Config::SERVICE_UUID
        );

        advertising->enableScanResponse(true);

        advertising->setName(
            Config::DEVICE_NAME
        );

        if (!advertising->start()) {

            Serial.println("[ERROR] Advertising failed");

            return false;
        }

        Serial.println("[BLE] Advertising started");

        Serial.printf(
            "[BLE] Device: %s\n",
            Config::DEVICE_NAME
        );

        Serial.printf(
            "[BLE] Service: %s\n",
            Config::SERVICE_UUID
        );

        Serial.printf(
            "[BLE] Write: %s\n",
            Config::WRITE_UUID
        );

        Serial.printf(
            "[BLE] Notify: %s\n",
            Config::NOTIFY_UUID
        );

        return true;
    }

    void clearPendingResponse() {

        pendingResponse = "";

        responseOffset = 0;
        responsePending = false;
    }

    void updateConnection() {

        if (!bluetoothReady || server == nullptr) {
            return;
        }

        bool connected =
            server->getConnectedCount() > 0;

        if (connected != previouslyConnected) {

            clearPendingResponse();

            if (!connected) {

                xQueueReset(commandQueue);

            } else {

                ELM327::reset();

                Serial.println(
                    "[ELM327] New adapter session"
                );
            }

            previouslyConnected = connected;
        }
    }

    void processNextCommand() {

        if (!bluetoothReady ||
            !previouslyConnected ||
            responsePending ||
            commandQueue == nullptr) {

            return;
        }

        QueuedCommand command{};

        if (xQueueReceive(
                commandQueue,
                &command,
                0
            ) != pdTRUE) {

            return;
        }

        Serial.printf(
            "[RX] %s\n",
            command.data
        );

        ELM327::CommandResponse response =
            ELM327::processCommand(
                String(command.data)
            );

        Serial.printf(
            "[ELM327] %s\n",
            ELM327::getStatusName(
                response.status
            )
        );

        if (!response.shouldRespond) {

            Serial.println(
                "[FAULT] Response intentionally suppressed"
            );

            return;
        }

        if (response.data.length() >
            Config::MAX_RESPONSE_LENGTH) {

            Serial.println("[ERROR] Response too long");

            return;
        }

        pendingResponse = response.data;

        responseOffset = 0;

        nextFragmentTime =
            millis() + Config::RESPONSE_DELAY_MS;

        responsePending = true;

        Serial.print("[TX] ");
        Serial.println(pendingResponse);
    }

    void sendResponseFragment() {

        if (!responsePending ||
            !previouslyConnected ||
            notifyCharacteristic == nullptr) {

            return;
        }

        uint32_t now = millis();

        if (static_cast<int32_t>(
                now - nextFragmentTime
            ) < 0) {

            return;
        }

        size_t remaining =
            pendingResponse.length() - responseOffset;

        if (remaining == 0) {

            clearPendingResponse();

            return;
        }

        size_t chunkSize =
            remaining > Config::BLE_CHUNK_SIZE
                ? Config::BLE_CHUNK_SIZE
                : remaining;

        const uint8_t* chunk =
            reinterpret_cast<const uint8_t*>(
                pendingResponse.c_str() +
                responseOffset
            );

        notifyCharacteristic->setValue(
            chunk,
            chunkSize
        );

        if (!notifyCharacteristic->notify()) {

            Serial.println("[BLE] Notification failed");

            clearPendingResponse();

            return;
        }

        responseOffset += chunkSize;

        nextFragmentTime =
            now + Config::FRAGMENT_DELAY_MS;

        if (responseOffset >=
            pendingResponse.length()) {

            clearPendingResponse();
        }
    }

    void activateFault(
        Vehicle::FaultMode fault
    ) {
        Vehicle::setFault(fault);

        Serial.printf(
            "[FAULT] %s\n",
            Vehicle::getFaultName()
        );
    }

    void handleSerialCommand(char command) {

        using Vehicle::FaultMode;

        switch (command) {

            case '0':

                Vehicle::clearFault();

                Serial.println("[FAULT] Cleared");

                break;

            case '1':
                activateFault(FaultMode::Overheating);
                break;

            case '2':
                activateFault(FaultMode::LowVoltage);
                break;

            case '3':
                activateFault(FaultMode::HighVoltage);
                break;

            case '4':
                activateFault(FaultMode::ExcessiveRPM);
                break;

            case '5':
                activateFault(FaultMode::HighEngineLoad);
                break;

            case '6':
                activateFault(FaultMode::LeanFuelMixture);
                break;

            case '7':
                activateFault(FaultMode::RichFuelMixture);
                break;

            case '8':
                activateFault(FaultMode::LowFuelPressure);
                break;

            case '9':
                activateFault(FaultMode::SensorUnavailable);
                break;

            case 'm':
                activateFault(FaultMode::MalformedResponse);
                break;

            case 't':
                activateFault(FaultMode::CommunicationTimeout);
                break;

            case 'e':

                Vehicle::startEngine();

                Serial.println("[ENGINE] Started");

                break;

            case 's':

                Vehicle::stopEngine();

                Serial.println("[ENGINE] Stopped");

                break;

            case 'i':

                Vehicle::setIgnition(
                    !Vehicle::getState().ignitionOn
                );

                Serial.printf(
                    "[IGNITION] %s\n",
                    Vehicle::getState().ignitionOn
                        ? "ON"
                        : "OFF"
                );

                break;

            case 'r':

                Vehicle::reset();
                Vehicle::startEngine();

                Serial.println("[VEHICLE] Reset");

                break;

            case 'p':

                printStatus();

                break;

            case 'a':

                automaticStatus = !automaticStatus;

                Serial.printf(
                    "[STATUS] Automatic output %s\n",
                    automaticStatus
                        ? "ENABLED"
                        : "DISABLED"
                );

                break;

            case 'h':

                printHelp();

                break;

            case '\r':
            case '\n':
            case ' ':

                break;

            default:

                Serial.println(
                    "[ERROR] Unknown command. Press h."
                );

                break;
        }
    }
}

void setup() {

    Serial.begin(Config::SERIAL_BAUD);

    delay(1000);

    Serial.println();
    Serial.println("================================");
    Serial.println(" DRIVESENSE OBD EMULATOR");
    Serial.printf(
        " Firmware: %s\n",
        Config::FIRMWARE_VERSION
    );
    Serial.println(" SIMULATED VEHICLE ONLY");
    Serial.println("================================");

    Vehicle::begin();

    Serial.println("[OK] Virtual vehicle initialized");

    ELM327::begin();

    Serial.println("[OK] ELM327 protocol initialized");

    bluetoothReady = initializeBluetooth();

    if (bluetoothReady) {

        Serial.println("[OK] Bluetooth initialized");

    } else {

        Serial.println("[ERROR] Bluetooth initialization failed");
    }

    printHelp();
    printStatus();
}

void loop() {

    Vehicle::update();

    updateConnection();

    while (Serial.available() > 0) {

        char command = Serial.read();

        handleSerialCommand(command);
    }

    processNextCommand();

    sendResponseFragment();

    if (automaticStatus &&
        millis() - lastStatusTime >= 5000) {

        lastStatusTime = millis();

        printStatus();
    }

    delay(1);
}
