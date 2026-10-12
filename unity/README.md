# Unity sender scripts

Copy the three `Runtime/*.cs` files into the Unity project's Assets scripts folder. Add `QuestXRHandReader` to an active scene object and enable `streamToMac` in the Inspector. It creates/starts `QuestHandTcpBridge` on the same object. `recordJsonl` controls local headset recordings. Use an active XR Hands provider with right-hand joint tracking and tracked head pose.

The source project uses Unity 6000.6.4f1, Meta XR Core 207.0.0, and OpenXR 1.18.0, with `UnityEngine.XR.Hands` available. These scripts are source snapshots, not a standalone configured Unity project: enable the Quest/OpenXR hand-tracking features and configure the XR origin/provider in the target project. Do not copy duplicate class definitions into a project where the same scripts already exist.

`MetaToUmeTrackAdapter` maps XR Hands joints to the existing UmeTrack 21-point layout. The reader emits `quest_hand_frame_v1` JSONL in tracking-space metres, including `head_tracking_valid` and tracking-space `head_yaw_tracking_deg`. Headset TCP always targets 127.0.0.1:8765; see `../meta_gesture/README.md` for the computer's 8765/8766 services and adb reverse mapping.

The bridge exposes `GestureReceived` for events and `StaticGestureChanged` for held poses. The application owns UI ray hit-testing and action debouncing. No Gallery UI, scene, paid assets, package cache or APK is included here. C# scripts were copied from the working Unity project; this repository does not contain a Unity compilation harness.
