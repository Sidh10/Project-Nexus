# Nexus Frontend

Flutter application for the **Project Nexus** supply chain resilience engine — providing a logistics operations dashboard and a driver mobile app.

---

## Prerequisites

| Tool | Minimum Version | Install |
|------|----------------|---------|
| Flutter SDK | 3.22+ | [flutter.dev/get-started](https://flutter.dev/get-started) |
| Dart SDK | 3.0+ | Bundled with Flutter |
| Android Studio / Xcode | Latest | For emulators & device builds |
| Firebase CLI | Latest | `npm install -g firebase-tools` |

---

## 1. Clone & Navigate

```bash
git clone <your-repo-url>
cd nexus_frontend
```

---

## 2. Install Flutter Dependencies

```bash
flutter pub get
```

---

## 3. Configure Firebase

1. Create a Firebase project at [console.firebase.google.com](https://console.firebase.google.com).
2. Install the FlutterFire CLI:
   ```bash
   dart pub global activate flutterfire_cli
   ```
3. Configure your project (this auto-generates `firebase_options.dart`):
   ```bash
   flutterfire configure
   ```
4. Import the generated options in `main.dart`:
   ```dart
   import 'firebase_options.dart';
   // ...
   await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
   ```

---

## 4. Configure Google Maps

### Android (`android/app/src/main/AndroidManifest.xml`)
```xml
<meta-data
    android:name="com.google.android.geo.API_KEY"
    android:value="YOUR_API_KEY"/>
```

### iOS (`ios/Runner/AppDelegate.swift`)
```swift
GMSServices.provideAPIKey("YOUR_API_KEY")
```

---

## 5. Run the App

```bash
# List available devices
flutter devices

# Run on a specific device
flutter run -d <device-id>

# Run in debug mode (default)
flutter run
```

---

## 6. Project Structure

```
nexus_frontend/
├── lib/
│   ├── main.dart          # App entry point, routing
│   ├── models/            # Data models (Shipment, Driver, Route, etc.)
│   ├── services/          # API, Firebase & Maps service classes
│   ├── screens/           # Full-page UI screens
│   │   ├── dashboard_screen.dart
│   │   └── driver_screen.dart
│   └── widgets/           # Reusable UI components
├── assets/                # Images, fonts, icons
└── pubspec.yaml           # Dependencies & asset declarations
```

---

## 7. Build for Production

```bash
# Android APK
flutter build apk --release

# Android App Bundle
flutter build appbundle --release

# iOS (macOS only)
flutter build ios --release
```

---

## Available Routes

| Route | Screen | Description |
|-------|--------|-------------|
| `/dashboard` | `DashboardScreen` | Fleet overview, shipment KPIs |
| `/driver` | `DriverScreen` | Route map, delivery queue |
