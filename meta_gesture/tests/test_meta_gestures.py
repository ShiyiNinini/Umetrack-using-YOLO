import sys,socket,threading,json,unittest
from pathlib import Path
from meta_gesture.server import make_engine,serve_connection
from meta_gesture.core.schema import HandSample,TrackingFrame
from meta_gesture.tests.fixtures import synthetic_hand,thumb_points

class MetaGestureTests(unittest.TestCase):
    def feed(self,engine,p,i,valid=True):
        return engine.update(TrackingFrame(i,i/30,(HandSample(1,'right',1,valid,p if valid else None),),'quest_tracking'))
    def test_numbers_hold_and_release_scale_independent(self):
        for n in (1,2,3):
            for scale in (.7,1.5):
                eng=make_engine('meta_all')
                pattern={f:('extended' if k<n else 'curled') for k,f in enumerate(('index','middle','ring','pinky'))}
                p=synthetic_hand(**pattern,thumb='tucked')*scale+[0,0,500]
                self.assertEqual(self.feed(eng,p,0).states,())
                for i in range(1,12):r=self.feed(eng,p,i)
                self.assertEqual([s.gesture for s in r.states],[f'number_{n}'])
                self.assertEqual(self.feed(eng,p,12,False).states,())
    def test_thumb_up_axis_is_quest_positive_y(self):
        for up,label in ((False,'thumbs_up'),(True,'thumbs_down')):
            eng=make_engine('meta_all');p=thumb_points(up=up)
            for i in range(12):r=self.feed(eng,p,i)
            self.assertEqual([s.gesture for s in r.states],[label])
            self.assertEqual(self.feed(eng,p,12,False).states,())
    def test_click_once_on_release_not_held(self):
        eng=make_engine('meta_all');p=synthetic_hand(middle='curled',ring='curled',pinky='curled',thumb='extended');events=[]
        for i in range(20):
            q=p.copy()
            if 6<=i<=11:q[0]=q[1]+[2,0,0]
            events.extend(self.feed(eng,q,i).events)
        self.assertEqual([e.gesture for e in events],['single_click'])
    def test_click_tracking_loss_cancels(self):
        eng=make_engine('meta_all');p=synthetic_hand();events=[]
        for i in range(15):
            q=p.copy()
            if 6<=i<=11:q[0]=q[1]+[2,0,0]
            events.extend(self.feed(eng,q,i,valid=i!=9).events)
        self.assertEqual(events,[])
    def test_static_state_over_socket_and_recording(self):
        import io
        server,client=socket.socketpair();errors=[];record=io.BytesIO()
        def worker():
            with server:
                try:serve_connection(server,lambda _:None,'meta_all',record)
                except Exception as e:errors.append(e)
        thread=threading.Thread(target=worker);thread.start();reader=client.makefile('rb');client.settimeout(3)
        p=synthetic_hand(middle='curled',ring='curled',pinky='curled',thumb='tucked')/1000
        for i in range(12):
            r=dict(schema_version='quest_hand_frame_v1',coordinate_units='m',coordinate_frame='quest_tracking',landmark_layout='umetrack_21',frame_id=i,timestamp_s=i/30,valid=True,tracked=True,hand_id=1,handedness='right',segment_id=1,landmarks_tracking_m=[dict(zip(('x','y','z'),v)) for v in p])
            client.sendall((json.dumps(r)+'\n').encode());reply=json.loads(reader.readline())
        self.assertEqual([s['gesture'] for s in reply['states']],['number_1'])
        self.assertEqual(reply['events'],[])
        reader.close();client.close();thread.join(3);self.assertFalse(thread.is_alive());self.assertEqual(errors,[])
        self.assertEqual(len(record.getvalue().splitlines()),12)

if __name__=='__main__':unittest.main()
