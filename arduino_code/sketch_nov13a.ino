#include <ESP8266WiFi.h>
#include <PubSubClient.h>
const char* ssid = "Project";
const char* password = "12345678";
// const char* ssid = "TUGVA-KASTAMONU";
// const char* password = "Tgv@2024!!";

const char* mqtt_server = "192.168.43.38";
WiFiClient espClient;
PubSubClient client(espClient);

#define DROWSY_PIN 16   // GPIO16
#define No_face_pin 5
#define BUTTON_PIN 12   


void callback(char* topic, byte* payload, unsigned int length) {
  String msg = "";

  for (int i = 0; i < length; i++) {
    msg += (char)payload[i];
  }

  msg.trim();   

  Serial.print("Topic: ");
  Serial.print(topic);
  Serial.print(" | Message: ");
  Serial.println(msg);

  if (String(topic) == "car/drowsiness") {

    if (msg == "DROWSY") {
      digitalWrite(DROWSY_PIN, HIGH);
      digitalWrite(No_face_pin, LOW);
    } 
 
    else if (msg == "NORMAL") {
      digitalWrite(DROWSY_PIN, LOW);
      digitalWrite(No_face_pin, LOW);
    }
    else if (msg == "No_face" || msg =="HEAD_TILT") {
      digitalWrite(No_face_pin, HIGH);
      digitalWrite(DROWSY_PIN, LOW);
    }
        else if (msg == "RESET") {
      digitalWrite(DROWSY_PIN, LOW);
      digitalWrite(No_face_pin, LOW);
    }
  }
}

void reconnect() {
  while (!client.connected()) {
    Serial.print("Connecting to MQTT...");
    if (client.connect("ESP8266_Drowsy_Client")) {
      Serial.println("connected!");
      client.subscribe("car/drowsiness");
    } else {
      Serial.print("failed, rc=");
      Serial.println(client.state());
      delay(2000);
    }
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(DROWSY_PIN, OUTPUT);
  pinMode(No_face_pin, OUTPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);  


  digitalWrite(DROWSY_PIN, LOW);
  digitalWrite(No_face_pin, LOW);

  // WiFi
  WiFi.begin(ssid, password);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWiFi Connected!");

  // MQTT
  client.setServer(mqtt_server, 1883);
  client.setCallback(callback);
}


void loop() {
  if (!client.connected()) {
    reconnect();
  }
  client.loop();

   static bool lastButtonState = HIGH;
  bool buttonState = digitalRead(BUTTON_PIN);

  if (lastButtonState == HIGH && buttonState == LOW) {


    digitalWrite(DROWSY_PIN, LOW);
    digitalWrite(No_face_pin, LOW);

    delay(300);  // debounce
  }

  lastButtonState = buttonState;
}

