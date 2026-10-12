using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

// Owned by QuestXRHandReader; all socket operations stay off Unity's main thread.
public sealed class QuestHandTcpBridge : MonoBehaviour
{
    private sealed class Session
    {
        public readonly object Gate = new object();
        public readonly ConcurrentQueue<string> Messages = new ConcurrentQueue<string>();
        public bool Running = true;
        public string Pending;
        public TcpClient Client;
        public Thread Worker;
    }
    private Session session;
    private double nextSend;
    private bool wasValid;
    public string LastGesture { get; private set; }
    public event Action<string> GestureReceived;
    public string ActiveStaticGesture { get; private set; }
    public event Action<string> StaticGestureChanged;

    private void SetStaticGesture(string gesture)
    {
        if (ActiveStaticGesture == gesture) return;
        ActiveStaticGesture = gesture;
        Debug.Log("U21_STATE: " + (gesture ?? "none"));
        StaticGestureChanged?.Invoke(gesture);
    }

    [Serializable] private class EventData { public string gesture; }
    [Serializable] private class ResultData
    {
        public string schema_version;
        public EventData[] events;
        public EventData[] states;
    }

    public void StartBridge()
    {
        StopBridge();
        nextSend = 0;
        wasValid = false;
        session = new Session();
        Session owner = session;
        owner.Worker = new Thread(() => Run(owner));
        owner.Worker.IsBackground = true;
        owner.Worker.Name = "Quest USB gesture bridge";
        owner.Worker.Start();
    }

    public void StopBridge()
    {
        Session owner = session;
        session = null;
        if (owner == null) return;
        lock (owner.Gate)
        {
            owner.Running = false;
            owner.Pending = null;
            owner.Client?.Close();
            Monitor.PulseAll(owner.Gate);
        }
        // Closing the socket interrupts blocked I/O; do not wait on the render thread.
    }

    public bool WantsFrame(double timestamp, bool valid)
    {
        if (session == null) return false;
        return timestamp >= nextSend || (wasValid && !valid);
    }

    public void OfferFrame(string json, double timestamp, bool valid)
    {
        Session owner = session;
        if (owner == null) return;
        nextSend = Math.Max(nextSend + 1.0 / 30.0, timestamp);
        wasValid = valid;
        lock (owner.Gate)
        {
            if (!owner.Running) return;
            // Latest data wins under backpressure. Segment IDs on recovery
            // prevent motion from crossing loss even if an invalid frame is replaced.
            owner.Pending = json;
            Monitor.PulseAll(owner.Gate);
        }
    }

    private static void Run(Session owner)
    {
        while (true)
        {
            TcpClient client;
            lock (owner.Gate)
            {
                if (!owner.Running) return;
                client = new TcpClient();
                owner.Client = client;
            }
            try
            {
                var connect = client.BeginConnect("127.0.0.1", 8765, null, null);
                using (connect.AsyncWaitHandle)
                {
                    if (!connect.AsyncWaitHandle.WaitOne(1500))
                        throw new IOException("USB TCP connect timed out");
                    client.EndConnect(connect);
                }
                client.NoDelay = true;
                client.ReceiveTimeout = 1500;
                client.SendTimeout = 1500;
                owner.Messages.Enqueue("connected");
                using (NetworkStream stream = client.GetStream())
                using (var reader = new StreamReader(stream, new UTF8Encoding(false)))
                using (var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true })
                {
                    while (true)
                    {
                        string frame;
                        lock (owner.Gate)
                        {
                            while (owner.Running && owner.Pending == null)
                                Monitor.Wait(owner.Gate, 500);
                            if (!owner.Running) return;
                            frame = owner.Pending;
                            owner.Pending = null;
                        }
                        writer.WriteLine(frame);
                        string reply = reader.ReadLine();
                        if (reply == null) throw new IOException("Mac closed connection");
                        // Empty states clear a previously active static gesture.
                        // Queue every result snapshot, including states=[]/events=[].
                        owner.Messages.Enqueue(reply);
                    }
                }
            }
            catch (Exception error) when (error is IOException || error is SocketException || error is ObjectDisposedException)
            {
                lock (owner.Gate)
                    if (!owner.Running) return;
                owner.Messages.Enqueue("reconnecting: " + error.Message);
            }
            finally
            {
                client.Close();
                lock (owner.Gate)
                    if (owner.Client == client) owner.Client = null;
            }
            lock (owner.Gate)
            {
                if (!owner.Running) return;
                Monitor.Wait(owner.Gate, 1000);
            }
        }
    }

    void Update()
    {
        Session owner = session;
        if (owner == null) return;
        while (owner.Messages.TryDequeue(out string message))
        {
            if (!message.StartsWith("{"))
            {
                SetStaticGesture(null);
                Debug.Log("U21_TCP: " + message);
                continue;
            }
            ResultData result = JsonUtility.FromJson<ResultData>(message);
            if (result == null || result.schema_version != "gesture_result_v1") continue;
            SetStaticGesture(result.states != null && result.states.Length == 1
                ? result.states[0].gesture : null);
            if (result.events == null) continue;
            foreach (EventData gestureEvent in result.events)
            {
                LastGesture = gestureEvent.gesture;
                Debug.Log("U21_GESTURE: " + LastGesture);
                GestureReceived?.Invoke(LastGesture);
            }
        }
    }

    void OnDisable() { StopBridge(); }
    void OnDestroy() { StopBridge(); }
}
