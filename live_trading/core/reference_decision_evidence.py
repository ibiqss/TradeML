"""Lossless bounded feature evidence retained with each atomic decision batch."""
import base64
import hashlib
import json
import zlib


def encode(frame):
    raw=frame.to_json(orient='split',date_format='iso').encode()
    return dict(schema_version='reference_decision_features_v1',encoding='zlib+base64',
                sha256=hashlib.sha256(raw).hexdigest(),uncompressed_bytes=len(raw),
                feature_contract=frame.attrs.get('three_reference_feature_contract'),
                data=base64.b64encode(zlib.compress(raw)).decode('ascii'))


def decode(payload):
    if payload.get('schema_version')!='reference_decision_features_v1' or payload.get('encoding')!='zlib+base64':
        raise ValueError('decision feature evidence schema mismatch')
    expected=payload['uncompressed_bytes']
    if type(expected) is not int or not 0<expected<=16*1024*1024:
        raise ValueError('decision evidence size invalid')
    decoder=zlib.decompressobj()
    raw=decoder.decompress(base64.b64decode(payload['data'],validate=True),expected+1)
    if len(raw)!=expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError('decision feature evidence length mismatch')
    if hashlib.sha256(raw).hexdigest()!=payload['sha256']:
        raise ValueError('decision feature evidence hash mismatch')
    return json.loads(raw)
