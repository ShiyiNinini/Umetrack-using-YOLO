using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.XR.Hands;
using UnityEngine.XR;

public class QuestXRHandReader : MonoBehaviour
{
    [SerializeField] private bool recordJsonl = true;
    [SerializeField] private bool streamToMac = true;
    private QuestHandTcpBridge tcpBridge;
    [SerializeField] private bool logAll26Joints = false;
    [SerializeField, Min(0.1f)] private float logIntervalSeconds = 2f;

    private readonly Vector3[] landmarks21 = new Vector3[21];
    private readonly Vector3[] landmarksTracking21 = new Vector3[21];
    private readonly List<XRNodeState> headNodes = new List<XRNodeState>();
    private readonly List<XRHandSubsystem> subsystems = new List<XRHandSubsystem>();
    private readonly Dictionary<string, int> failures = new Dictionary<string, int>();
    private XRHandSubsystem handSubsystem;
    private StreamWriter recording;
    private long frameId;
    private int segmentId;
    private int lastDynamicFrame = -1;
    private bool previousFrameValid;
    // Read-only gate for interaction consumers; never expose stale joint arrays.
    public bool HasFreshTracking => previousFrameValid &&
        Time.realtimeSinceStartupAsDouble - previousTimestamp <= 0.25;
    private double previousTimestamp;
    private int samples;
    private int validSamples;
    private double windowStart;
    private double nextLogTime;
    private double nextSearchTime;

    [Serializable]
    private class RecordedFrame
    {
        public string schema_version = "quest_hand_frame_v1";
        public long frame_id;
        public double timestamp_s;
        public string timestamp_source = "unity_monotonic_read_time";
        public string coordinate_frame = "quest_tracking";
        public string coordinate_units = "m";
        public string landmark_layout = "umetrack_21";
        public int hand_id = 1;
        public string handedness = "right";
        public int segment_id;
        public bool tracked;
        public bool valid;
        public string failure_reason;
        public Vector3[] landmarks_tracking_m;
        public Vector3[] landmarks_wrist_local_m;
        public Pose wrist_tracking_pose;
        public bool head_tracking_valid;
        public float head_yaw_tracking_deg;
    }

    private readonly RecordedFrame currentFrame = new RecordedFrame();

    void OnEnable()
    {
        frameId = 0;
        segmentId = 0;
        lastDynamicFrame = -1;
        previousFrameValid = false;
        previousTimestamp = 0.0;
        samples = validSamples = 0;
        failures.Clear();
        windowStart = Time.realtimeSinceStartupAsDouble;
        nextLogTime = windowStart + Math.Max(0.1, logIntervalSeconds);
        nextSearchTime = windowStart;
        if (streamToMac)
        {
            tcpBridge = GetComponent<QuestHandTcpBridge>();
            if (tcpBridge == null) tcpBridge = gameObject.AddComponent<QuestHandTcpBridge>();
            tcpBridge.StartBridge();
        }
        OpenRecording();
        FindHandSubsystem();
        Debug.Log("U21_DEBUG: Reader started; Dynamic updates; positions=m; timestamp=read_time");
    }

    void OnDisable()
    {
        DetachSubsystem();
        if (tcpBridge != null) tcpBridge.StopBridge();
        CloseRecording();
        previousFrameValid = false;
    }

    private void DetachSubsystem()
    {
        if (handSubsystem != null)
            handSubsystem.updatedHands -= OnHandsUpdated;
        handSubsystem = null;
    }

    private void FindHandSubsystem()
    {
        DetachSubsystem();
        subsystems.Clear();
        SubsystemManager.GetSubsystems(subsystems);
        foreach (XRHandSubsystem subsystem in subsystems)
        {
            if (!subsystem.running) continue;
            handSubsystem = subsystem;
            handSubsystem.updatedHands += OnHandsUpdated;
            Debug.Log("U21_DEBUG: XRHandSubsystem connected");
            break;
        }
    }

    void Update()
    {
        double now = Time.realtimeSinceStartupAsDouble;
        if (handSubsystem == null || !handSubsystem.running)
        {
            // Record an explicit loss when the subsystem stops delivering updates.
            if (previousFrameValid)
                ProcessFrame(now, false, false, Pose.identity, "subsystem_unavailable");
            if (now >= nextSearchTime)
            {
                nextSearchTime = now + 1.0;
                FindHandSubsystem();
            }
        }
        if (now >= nextLogTime)
            LogSummary(now);
    }

    private void OnHandsUpdated(XRHandSubsystem subsystem,
        XRHandSubsystem.UpdateSuccessFlags flags,
        XRHandSubsystem.UpdateType updateType)
    {
        // BeforeRender is for visuals; counting it would duplicate sampling.
        if (updateType != XRHandSubsystem.UpdateType.Dynamic ||
            subsystem != handSubsystem || Time.frameCount == lastDynamicFrame)
            return;
        lastDynamicFrame = Time.frameCount;
        XRHand hand = subsystem.rightHand;
        double timestamp = Time.realtimeSinceStartupAsDouble;
        Pose wrist = Pose.identity;
        string reason;
        bool valid;
        if (!hand.isTracked)
        {
            valid = false;
            reason = "hand_untracked";
        }
        else if ((flags & XRHandSubsystem.UpdateSuccessFlags.RightHandJoints) == 0)
        {
            valid = false;
            reason = "right_joint_update_missing";
        }
        else
        {
            valid = MetaToUmeTrackAdapter.TryConvert(hand, landmarks21,
                landmarksTracking21, out wrist, out reason);
        }
        ProcessFrame(timestamp, hand.isTracked, valid, wrist, reason);
        if (logAll26Joints && valid && timestamp >= nextLogTime)
            Log26Joints(hand, wrist);
    }

    private void ProcessFrame(double timestamp, bool tracked,
        bool valid, Pose wrist, string reason)
    {
        frameId++;
        samples++;
        if (valid)
        {
            if (!previousFrameValid || timestamp - previousTimestamp > 0.25) segmentId++;
            validSamples++;
        }
        else
        {
            reason = reason ?? "unknown_failure";
            failures.TryGetValue(reason, out int count);
            failures[reason] = count + 1;
        }
        previousFrameValid = valid;
        previousTimestamp = timestamp;
        currentFrame.frame_id = frameId;
        currentFrame.timestamp_s = timestamp;
        currentFrame.segment_id = segmentId;
        currentFrame.tracked = tracked;
        currentFrame.valid = valid;
        currentFrame.failure_reason = valid ? null : reason;
        // Invalid frames never serialize stale or partially written arrays.
        currentFrame.landmarks_tracking_m = valid ? landmarksTracking21 : null;
        currentFrame.landmarks_wrist_local_m = valid ? landmarks21 : null;
        currentFrame.wrist_tracking_pose = valid ? wrist : Pose.identity;
        // XRNode rotation and XR Hands joints share the tracking-space origin.
        // Avoid Camera.transform rotation, which may include the rig's world rotation.
        currentFrame.head_tracking_valid = false;
        currentFrame.head_yaw_tracking_deg = 0f;
        InputTracking.GetNodeStates(headNodes);
        foreach (XRNodeState node in headNodes)
        {
            if (node.nodeType != XRNode.Head || !node.tracked ||
                !node.TryGetRotation(out Quaternion rotation)) continue;
            Vector3 forward = rotation * Vector3.forward;
            if (forward.x * forward.x + forward.z * forward.z < 0.01f) break;
            currentFrame.head_yaw_tracking_deg = Mathf.Atan2(forward.x, forward.z) * Mathf.Rad2Deg;
            currentFrame.head_tracking_valid = true;
            break;
        }
        bool send = tcpBridge != null && tcpBridge.WantsFrame(timestamp, valid);
        string json = (recording != null || send) ? JsonUtility.ToJson(currentFrame) : null;
        if (send) tcpBridge.OfferFrame(json, timestamp, valid);
        if (recording != null)
        {
            try { recording.WriteLine(json); }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
            {
                Debug.LogError("U21_DEBUG: Recording failed: " + error.Message);
                CloseRecording();
            }
        }
    }

    private void LogSummary(double now)
    {
        double elapsed = Math.Max(1e-9, now - windowStart);
        double validRatio = samples == 0 ? 0.0 : 100.0 * validSamples / samples;
        Debug.Log($"U21_DEBUG: samples={samples} valid={validSamples} " +
            $"valid_ratio={validRatio:F1}% callback_hz={samples / elapsed:F1} " +
            $"segment={segmentId} latest_valid={previousFrameValid}");
        foreach (KeyValuePair<string, int> failure in failures)
            Debug.LogWarning($"U21_DEBUG: failure={failure.Key} count={failure.Value}");
        if (previousFrameValid)
        {
            Debug.Log("U21_DEBUG: WristLocal=" + landmarks21[5].ToString("F4") +
                " WristTracking=" + landmarksTracking21[5].ToString("F4") +
                " PalmTracking=" + landmarksTracking21[20].ToString("F4"));
        }
        if (handSubsystem == null || !handSubsystem.running)
            Debug.LogWarning("U21_DEBUG: Subsystem unavailable");
        if (recording != null)
        {
            try { recording.Flush(); }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
            {
                Debug.LogError("U21_DEBUG: Recording flush failed: " + error.Message);
                CloseRecording();
            }
        }
        samples = validSamples = 0;
        failures.Clear();
        windowStart = now;
        nextLogTime = now + Math.Max(0.1, logIntervalSeconds);
    }

    private void OpenRecording()
    {
        if (!recordJsonl) return;
        try
        {
            string directory = Path.Combine(Application.persistentDataPath, "QuestHandRecordings");
            Directory.CreateDirectory(directory);
            string filename = "right_hand_" + DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff") +
                "_" + Guid.NewGuid().ToString("N").Substring(0, 8) + ".jsonl";
            string path = Path.Combine(directory, filename);
            recording = new StreamWriter(path, false, new UTF8Encoding(false));
            Debug.Log("U21_RECORD: " + path);
        }
        catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
        {
            Debug.LogError("U21_DEBUG: Cannot open recording: " + error.Message);
        }
    }

    private void CloseRecording()
    {
        StreamWriter writer = recording;
        recording = null;
        if (writer == null) return;
        try { writer.Dispose(); }
        catch (IOException error)
        {
            Debug.LogWarning("U21_DEBUG: Cannot close recording: " + error.Message);
        }
    }

    private void Log26Joints(XRHand hand, Pose wrist)
    {
        Quaternion inverse = Quaternion.Inverse(wrist.rotation);
        int validCount = 0;
        Debug.Log("XR26: FRAME BEGIN");
        for (int i = XRHandJointID.BeginMarker.ToIndex();
            i < XRHandJointID.EndMarker.ToIndex(); i++)
        {
            XRHandJointID id = XRHandJointIDUtility.FromIndex(i);
            if (!hand.GetJoint(id).TryGetPose(out Pose pose))
            {
                Debug.Log($"XR26: {id} INVALID");
                continue;
            }
            Vector3 local = inverse * (pose.position - wrist.position);
            Debug.Log($"XR26: {id} X={local.x:F4} Y={local.y:F4} Z={local.z:F4}");
            validCount++;
        }
        Debug.Log($"XR26: Valid joints = {validCount}/26");
        Debug.Log("XR26: FRAME END");
    }
}
