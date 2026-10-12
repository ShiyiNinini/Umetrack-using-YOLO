
using UnityEngine;
using UnityEngine.XR.Hands;

public static class MetaToUmeTrackAdapter
{
    // UmeTrack landmark order: 0 - 20
    private static readonly XRHandJointID[] JointMap =
    {
        XRHandJointID.ThumbTip,           // 0
        XRHandJointID.IndexTip,           // 1
        XRHandJointID.MiddleTip,          // 2
        XRHandJointID.RingTip,            // 3
        XRHandJointID.LittleTip,          // 4

        XRHandJointID.Wrist,              // 5

        XRHandJointID.ThumbProximal,      // 6
        XRHandJointID.ThumbDistal,        // 7

        XRHandJointID.IndexProximal,      // 8
        XRHandJointID.IndexIntermediate,  // 9
        XRHandJointID.IndexDistal,        // 10

        XRHandJointID.MiddleProximal,     // 11
        XRHandJointID.MiddleIntermediate, // 12
        XRHandJointID.MiddleDistal,       // 13

        XRHandJointID.RingProximal,       // 14
        XRHandJointID.RingIntermediate,   // 15
        XRHandJointID.RingDistal,         // 16

        XRHandJointID.LittleProximal,     // 17
        XRHandJointID.LittleIntermediate, // 18
        XRHandJointID.LittleDistal,       // 19

        XRHandJointID.Palm                // 20
    };

    // Compatibility overload for callers that only need wrist-local points.
    public static bool TryConvert(
        XRHand hand, Vector3[] output, out Pose wristPose)
    {
        return TryConvert(hand, output, new Vector3[21],
            out wristPose, out _);
    }

    // Both arrays are valid only when this method returns true.
    // Positions are in metres, in the XR provider's tracking reference space.
    public static bool TryConvert(
        XRHand hand,
        Vector3[] wristLocalOutput,
        Vector3[] trackingOutput,
        out Pose wristPose,
        out string failureReason)
    {
        wristPose = Pose.identity;
        failureReason = null;
        if (wristLocalOutput == null || wristLocalOutput.Length != 21 ||
            trackingOutput == null || trackingOutput.Length != 21 ||
            ReferenceEquals(wristLocalOutput, trackingOutput))
        {
            failureReason = "output_arrays_invalid";
            return false;
        }
        if (!hand.isTracked)
            return Fail(wristLocalOutput, trackingOutput,
                ref wristPose, out failureReason, "hand_untracked");
        if (!hand.GetJoint(XRHandJointID.Wrist).TryGetPose(out wristPose))
            return Fail(wristLocalOutput, trackingOutput,
                ref wristPose, out failureReason, "wrist_pose_invalid");
        if (!IsFinite(wristPose.position) || !IsValid(wristPose.rotation))
            return Fail(wristLocalOutput, trackingOutput,
                ref wristPose, out failureReason, "wrist_pose_nonfinite_or_degenerate");

        Quaternion inverseRotation = Quaternion.Inverse(wristPose.rotation);
        for (int i = 0; i < JointMap.Length; i++)
        {
            if (!hand.GetJoint(JointMap[i]).TryGetPose(out Pose pose))
                return Fail(wristLocalOutput, trackingOutput,
                    ref wristPose, out failureReason,
                    "joint_pose_invalid:" + JointMap[i]);
            Vector3 local = inverseRotation * (pose.position - wristPose.position);
            if (!IsFinite(pose.position) || !IsFinite(local))
                return Fail(wristLocalOutput, trackingOutput,
                    ref wristPose, out failureReason,
                    "joint_position_nonfinite:" + JointMap[i]);
            trackingOutput[i] = pose.position;
            wristLocalOutput[i] = local;
        }
        return true;
    }

    private static bool Fail(Vector3[] local, Vector3[] tracking,
        ref Pose wrist, out string reason, string value)
    {
        // A failed conversion must never leave a partially refreshed frame.
        System.Array.Clear(local, 0, local.Length);
        System.Array.Clear(tracking, 0, tracking.Length);
        wrist = Pose.identity;
        reason = value;
        return false;
    }

    private static bool IsFinite(float value) =>
        !float.IsNaN(value) && !float.IsInfinity(value);

    private static bool IsFinite(Vector3 value) =>
        IsFinite(value.x) && IsFinite(value.y) && IsFinite(value.z);

    private static bool IsValid(Quaternion value)
    {
        float lengthSquared = value.x * value.x + value.y * value.y +
            value.z * value.z + value.w * value.w;
        return IsFinite(value.x) && IsFinite(value.y) && IsFinite(value.z) &&
            IsFinite(value.w) && IsFinite(lengthSquared) && lengthSquared > 1e-12f;
    }
}
