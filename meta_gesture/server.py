"""USB TCP bridge: Quest JSONL -> existing rule engine -> gesture_result_v1."""
import argparse
import json
import math
import socket
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .adapter import to_tracking_frame
from .core.engine import GestureEngine
from .meta_number import MetaNumberRecognizer
from .meta_single_click import MetaSingleClickRecognizer
from .meta_thumbs import MetaThumbsRecognizer
from .calibrated_meta_swipe import CalibratedMetaWristSwingRecognizer

MAX_LINE=32768

def make_engine(mode='meta_all',head_context=None):
    if mode != 'meta_all':
        raise ValueError('This snapshot supports the live meta_all profile only')
    latest=[]
    def factory():
        recognizer=CalibratedMetaWristSwingRecognizer(return_hold_s=.20)
        recognizer.head_context=head_context
        latest[:]=[recognizer]
        return recognizer
    engine=GestureEngine((factory,MetaThumbsRecognizer,MetaNumberRecognizer,MetaSingleClickRecognizer))
    engine.bridge_latest_recognizer=latest
    return engine

def serve_connection(connection, log, mode='meta_all', record_stream=None):
    # Every new connection owns fresh temporal state; no motion crosses reconnects.
    head_context={'valid':False}
    engine=make_engine(mode,head_context=head_context)
    connection.settimeout(1.0)
    buffer=b''
    frames=valid=0
    last_static=()
    last_reference=None
    window=time.monotonic()
    while True:
        try:data=connection.recv(8192)
        except socket.timeout:
            log('QUEST_TIMEOUT: no frames for 1s; disconnect/reset')
            return
        if not data:return
        buffer+=data
        while b'\n' in buffer:
            line,buffer=buffer.split(b'\n',1)
            if len(line)>MAX_LINE:raise ValueError('oversize frame')
            if not line:raise ValueError('empty frame')
            if record_stream is not None: record_stream.write(line+b'\n')
            record=json.loads(line)
            yaw=record.get('head_yaw_tracking_deg')
            head_context['valid']=(record.get('head_tracking_valid') is True
                                   and isinstance(yaw,(int,float)) and not isinstance(yaw,bool) and math.isfinite(yaw))
            if head_context['valid']:head_context['yaw_deg']=yaw
            frame=to_tracking_frame(record)
            result=engine.update(frame)
            frames+=1;valid+=int(record['valid'])
            if mode=='meta_all' and engine.bridge_latest_recognizer:
                reference=engine.bridge_latest_recognizer[0].reference_yaw_deg
                if reference!=last_reference:
                    log('QUEST_CALIBRATION: '+('required' if reference is None else f'neutral_yaw_deg={reference:.2f}'))
                    last_reference=reference
            payload=result.to_jsonable()
            payload['tracking_valid']=record['valid']
            connection.sendall((json.dumps(payload,separators=(',',':'))+'\n').encode())
            static=tuple(state.gesture for state in result.states)
            if static!=last_static:
                log('QUEST_STATE: '+(','.join(static) if static else 'none'))
                last_static=static
            for event in result.events:
                # Rule score is not a calibrated prediction probability.
                log(f'QUEST_GESTURE: {event.gesture} frame={frame.frame_id} t={frame.timestamp_s:.3f}')
            now=time.monotonic()
            if now-window>=2:
                if record_stream is not None: record_stream.flush()
                log(f'QUEST_LIVE: frames={frames} valid={valid} receive_hz={frames/(now-window):.1f}')
                if record['valid'] and engine.bridge_latest_recognizer:
                    recognizer=engine.bridge_latest_recognizer[0]
                    log(f'QUEST_RULE: mode={mode} state={recognizer.state} reason={recognizer.reason} metrics={json.dumps(recognizer.metrics,separators=(chr(44),chr(58)))}')
                frames=valid=0;window=now
        if len(buffer)>MAX_LINE:raise ValueError('oversize unfinished frame')

def run_server(host='127.0.0.1',port=8765,mode='meta_all',record_path=None):
    def log(message):print(message,flush=True)
    with (open(record_path,'ab') if record_path else nullcontext()) as record_stream, socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        listener.bind((host,port));listener.listen(2)
        reference_mode='head-relative natural calibration' if mode=='meta_all' else 'tracking-space axes'
        log(f'QUEST_SERVER: listening {host}:{port}; mode={mode}; reference={reference_mode}')
        while True:
            connection,address=listener.accept()
            log(f'QUEST_CONNECTED: {address[0]}')
            with connection:
                try:serve_connection(connection,log,mode,record_stream)
                except (OSError,ValueError,KeyError,TypeError) as error:
                    log(f'QUEST_DISCONNECTED: {type(error).__name__}: {error}')
            log('QUEST_DISCONNECTED: waiting for reconnect')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--mode',choices=('meta_all',),default='meta_all')
    parser.add_argument('--record-path',help='Optional exact received JSONL frame log for labelled trials')
    args=parser.parse_args()
    try:run_server(port=args.port,mode=args.mode,record_path=args.record_path)
    except KeyboardInterrupt:print('QUEST_SERVER: stopped',flush=True)
