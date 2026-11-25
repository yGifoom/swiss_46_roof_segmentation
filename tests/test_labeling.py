import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
from PIL import Image
import pytest

from roof_segmentation.datasets import build_dataset, read_catalog
from roof_segmentation.viewer.labeling import AnnotationConflict, LabelingService, rasterize
from roof_segmentation.viewer.segmenters import PointSegmenter
from roof_segmentation.viewer.server import make_server
from roof_segmentation.viewer.service import ViewerService, WMSProvider


@pytest.fixture
def workspace(tmp_path):
    image = np.full((128,128,3),[40,150,40],dtype=np.uint8)
    image[20:70,20:70]=[210,40,40]
    Image.fromarray(image).save(tmp_path/'image.png')
    Image.fromarray(np.zeros((128,128),dtype=np.uint8)).save(tmp_path/'automatic.png')
    Image.fromarray(np.zeros((128,128),dtype=np.uint8)).save(tmp_path/'invalid.png')
    geo={'bounds':[2538300,1152600,2538428,1152728],'crs':'EPSG:2056'}
    catalog=tmp_path/'source.json'
    catalog.write_text(json.dumps([{'id':'scene','split':'val','group':'block','aligned':True,
        'images':{'modern':{'path':'image.png',**geo}},'masks':{'automatic':{
            'path':'automatic.png','validity':'invalid.png','valid_pixels':0,'reference':'modern',**geo}}}]))
    viewer=ViewerService(catalog,WMSProvider(enabled=False))
    labeler=LabelingService(viewer,tmp_path/'manual')
    viewer.labeling=labeler
    return viewer,labeler


def open_frame(labeler):
    return labeler.open({'source':'catalog:modern','scene_id':'scene','size':128,'split':'train'})


def polygon(identifier,label,points):
    return {'id':identifier,'label':label,'points':points,'holes':[],'origin':'manual'}


def save_request(opened,**changes):
    request={'frame_id':opened['frame_id'],'base_revision':opened['annotations']['revision'],
        'fully_reviewed':False,'polygons':[
            polygon('roof','roof',[[20,20],[69,20],[69,69],[20,69]]),
            polygon('background','background',[[80,80],[100,80],[100,100],[80,100]]),
            polygon('ignore','ignore',[[30,30],[40,30],[40,40],[30,40]])]}
    request.update(changes)
    return request


def test_open_original_pixels_is_stable_and_does_not_write(workspace):
    viewer,labeler=workspace
    first=open_frame(labeler);second=open_frame(labeler)
    assert first['frame_id']==second['frame_id']
    assert first['frame']['split']=='val'
    assert first['frame']['original_pixels']
    assert not labeler.root.exists()
    assert len(labeler.frames)==1


def test_partial_review_validity_and_training_catalog(workspace):
    viewer,labeler=workspace
    source_before=(viewer.scenes[0].masks['automatic'].path).read_bytes()
    opened=open_frame(labeler)
    result=labeler.save(save_request(opened))
    doc=result['annotations']
    labels=np.array(Image.open(doc['labels_path']))
    valid=np.array(Image.open(doc['validity_path']))
    assert labels[25,25]==1 and valid[25,25]==1
    assert valid[35,35]==0 and labels[35,35]==1
    assert labels[90,90]==0 and valid[90,90]==1
    assert valid[110,110]==0  # Unreviewed background is not silently trusted.
    assert result['mask_source']=='manual_modern'
    scenes=read_catalog(result['catalog'])
    assert len(scenes)==1 and scenes[0].id=='scene' and scenes[0].split=='val'
    assert set(scenes[0].masks)=={'automatic','manual_modern'}
    assert scenes[0].group=='block'
    recipe={**result['recipe'],'size':128}
    sample=build_dataset(recipe,split='val')[0]
    assert sample['target_source']=='manual_modern'
    assert int(sample['valid'].sum())==int(valid.sum())
    assert viewer.scenes[0].masks['automatic'].path.read_bytes()==source_before


def test_reload_and_concurrent_save_conflict_preserve_revision(workspace):
    viewer,labeler=workspace
    opened=open_frame(labeler)
    result=labeler.save(save_request(opened))
    revision=result['annotations']['revision']
    with pytest.raises(AnnotationConflict):labeler.save(save_request(opened))
    reloaded=LabelingService(viewer,labeler.root).open({'frame_id':opened['frame_id']})
    assert reloaded['annotations']['revision']==revision
    assert len(reloaded['annotations']['polygons'])==3
    request=save_request(reloaded,fully_reviewed=True)
    next_revision=labeler.save(request)
    assert next_revision['annotations']['revision']!=revision
    assert Path(result['annotations']['labels_path']).exists()  # Immutable revision.
    validity=np.array(Image.open(next_revision['annotations']['validity_path']))
    assert validity[110,110]==1 and validity[35,35]==0


def test_manual_mask_never_trusts_missing_image_coverage():
    coverage=np.ones((64,64),dtype=bool);coverage[:8]=False
    _,valid,_=rasterize([],64,64,True,coverage)
    assert not valid[:8].any() and valid[8:].all()


@pytest.mark.parametrize('points',[
    [[-1,0],[20,0],[20,20]],[[0,0],[1,1],[2,2]],
    [[0,0],[30,30],[0,30],[30,0]],[[0,0],[float('nan'),5],[20,20]],
])
def test_bad_polygon_coordinates_are_rejected(points):
    with pytest.raises(ValueError):rasterize([polygon('bad','roof',points)],64,64,False,np.ones((64,64),bool))


def test_holes_remain_unreviewed_until_background_is_confirmed():
    shape=polygon('roof','roof',[[5,5],[50,5],[50,50],[5,50]])
    shape['holes']=[[[20,20],[30,20],[30,30],[20,30]]]
    labels,valid,_=rasterize([shape],64,64,False,np.ones((64,64),bool))
    assert valid[10,10] and labels[10,10]
    assert not valid[25,25] and not labels[25,25]


def test_grabcut_point_creates_roof_polygon(workspace):
    pytest.importorskip('cv2')
    viewer,labeler=workspace
    opened=open_frame(labeler)
    result=labeler.propose({'frame_id':opened['frame_id'],'points':[[45,45],[90,90]],
                           'labels':[1,0],'backend':'grabcut','radius':60,'tolerance':1})
    points=np.array(result['candidates'][0]['polygons'][0]['points'])
    assert points[:,0].min()>=19 and points[:,0].max()<=70
    assert points[:,1].min()>=19 and points[:,1].max()<=70
    assert not labeler.root.exists()  # Proposals never become accepted labels automatically.


def test_sam_prompts_embedding_cache_and_proposals(monkeypatch,tmp_path):
    pytest.importorskip('cv2')
    import sys
    from types import SimpleNamespace
    from roof_segmentation.viewer.segmenters import PointSegmenter
    checkpoint=tmp_path/'sam.pth';checkpoint.touch()
    calls=[]
    class Model:
        def eval(self):return self
        def to(self,device):assert device=='cpu';return self
    class Predictor:
        def __init__(self,model):pass
        def set_image(self,image):calls.append('embedding')
        def predict(self,**kwargs):
            calls.append(kwargs)
            mask=np.zeros((1,64,64),dtype=bool);mask[:,10:40,10:40]=True
            return mask,np.array([.9]),None
    monkeypatch.setitem(sys.modules,'segment_anything',SimpleNamespace(SamPredictor=Predictor,
                        sam_model_registry={'vit_b':lambda checkpoint:Model()}))
    segmenter=PointSegmenter(checkpoint)
    monkeypatch.setattr(segmenter,'capabilities',lambda:{'sam':True})
    for _ in range(2):
        result=segmenter.propose('frame',np.zeros((64,64,3),np.uint8),[[20,20]],[1],backend='sam')
        assert result['candidates'][0]['score']==.9
    assert calls.count('embedding')==1
    assert calls[1]['point_labels'].tolist()==[1]
    # An imperfect negative prompt used to discard every candidate and leave
    # the user stuck after just two clicks. Preserve the editable proposal and
    # report the mismatch instead of silently rejecting all masks.
    result=segmenter.propose('frame',np.zeros((64,64,3),np.uint8),[[20,20],[25,25]],[1,0],backend='sam')
    assert result['candidates'][0]['unmatched_clicks']==1
    assert 'does not match 1' in result['notice']


def test_frame_path_traversal_and_unknown_frames_are_rejected(workspace):
    viewer,labeler=workspace
    for identifier in ('../../secret','0'*32):
        with pytest.raises(ValueError):labeler.open({'frame_id':identifier})


def test_labeling_http_requires_token_and_supports_revision_conflicts(workspace):
    viewer,labeler=workspace
    server,token=make_server(viewer,port=0,token='test-label-token')
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    root=f'http://127.0.0.1:{server.server_port}'
    def post(path,payload):
        return json.load(urlopen(Request(root+path,data=json.dumps(payload).encode(),headers={
            'X-Viewer-Token':token,'Content-Type':'application/json'})))
    try:
        with pytest.raises(HTTPError) as error:urlopen(root+'/api/labeling/state')
        assert error.value.code==403
        with urlopen(root+'/label') as response:assert b'Click to segment' in response.read()
        opened=post('/api/labeling/open',{'source':'catalog:modern','scene_id':'scene','size':128})
        result=post('/api/labeling/save',save_request(opened))
        assert result['valid_pixels']>0
        with pytest.raises(HTTPError) as error:post('/api/labeling/save',save_request(opened))
        assert error.value.code==409
        catalog=json.load(urlopen(Request(root+'/api/labeling/catalog',headers={'X-Viewer-Token':token})))
        assert catalog['scenes'][0]['masks']['manual_modern']['reference']=='modern'
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)


def test_historical_annotation_registers_same_extent_and_preserves_split(workspace):
    import torch
    from roof_segmentation.viewer.service import Patch
    viewer,labeler=workspace
    class Maps:
        enabled=True
        def fetch(self,source,bounds,size):
            return Patch(torch.full((3,*size),.5),torch.ones(1,*size,dtype=torch.bool),'Test historical map')
    viewer.provider=Maps()
    opened=labeler.open({'source':'1946','scene_id':'scene','bounds':[2538300,1152600,2538428,1152728],
                        'size':128,'split':'train'})
    assert opened['frame']['split']=='val'
    saved=labeler.save(save_request(opened))
    scene=read_catalog(saved['catalog'])[0]
    assert scene.id=='scene' and set(scene.images)=={'modern','1946'}
    assert scene.masks['manual_1946'].reference=='1946'
    dataset=build_dataset(saved['recipe'],split='val')
    assert len(dataset)==1 and dataset[0]['target_source']=='manual_1946'


def test_reference_uses_exact_frame_bounds_without_transferring_labels(workspace):
    import torch
    from roof_segmentation.viewer.service import Patch
    viewer,labeler=workspace
    calls=[]
    class Maps:
        enabled=True
        def fetch(self,source,bounds,size):
            calls.append((source,bounds,size))
            return Patch(torch.full((3,*size),.5),torch.ones(1,*size,dtype=torch.bool),'Historical fixture')
    viewer.provider=Maps()
    opened=open_frame(labeler)
    reference=labeler.reference({'frame_id':opened['frame_id'],'source':'1946'})
    assert reference['bounds']==opened['frame']['bounds']
    assert calls==[('1946',opened['frame']['bounds'],(128,128))]
    assert reference['coverage_fraction']==1
    assert not labeler.root.exists()
    assert 'presence' in reference['notice']


def test_output_preview_matches_saved_rasters_and_manual_overrides_auto_invalid(workspace):
    import base64,io
    viewer,labeler=workspace
    opened=open_frame(labeler)
    query=save_request(opened)
    draft=labeler.output({**query,'mode':'draft'})
    mask=np.array(Image.open(io.BytesIO(base64.b64decode(draft['mask'].split(',')[1]))))
    valid=np.array(Image.open(io.BytesIO(base64.b64decode(draft['validity'].split(',')[1]))))
    assert mask[25,25]==255 and valid[25,25]==255
    assert valid[35,35]==0 and valid[110,110]==0
    assert not labeler.root.exists()
    saved=labeler.save(query)
    actual=labeler.output({'frame_id':opened['frame_id'],'mode':'saved'})
    assert actual['mask']==draft['mask'] and actual['validity']==draft['validity']
    assert actual['revision']==saved['annotations']['revision']
    assert actual['valid_pixels']==saved['valid_pixels']
    actual=labeler.output({**query,'mode':'draft','fully_reviewed':True})
    assert actual['valid_pixels']>draft['valid_pixels']


def test_missing_reference_or_unsaved_output_is_recoverable(workspace):
    viewer,labeler=workspace
    opened=open_frame(labeler)
    with pytest.raises(ValueError,match='available'):
        labeler.reference({'frame_id':opened['frame_id'],'source':'1946'})
    with pytest.raises(ValueError,match='Save'):
        labeler.output({'frame_id':opened['frame_id'],'mode':'saved'})
    assert labeler.save(save_request(opened))['valid_pixels']>0


def test_roof_brush_fills_holes_and_preserves_ignore_and_coverage():
    roof=polygon('roof','roof',[[5,5],[50,5],[50,50],[5,50]])
    roof['holes']=[[[20,20],[30,20],[30,30],[20,30]]]
    ignore=polygon('ignore','ignore',[[22,22],[24,22],[24,24],[22,24]])
    brush={'id':'fill','type':'brush','label':'roof','points':[[25,25]],'radius':8,'holes':[]}
    coverage=np.ones((64,64),dtype=bool);coverage[26,26]=False
    labels,valid,cleaned=rasterize([roof,ignore,brush],64,64,False,coverage)
    assert labels[25,25]==1 and valid[25,25]==1
    assert valid[20,20]==1  # Painted former courtyard/hole corner.
    assert valid[23,23]==0  # Explicit ignore wins over the brush.
    assert valid[26,26]==0  # Missing image coverage is never trusted.
    assert cleaned[2]['type']=='brush' and cleaned[2]['radius']==8
    _,without_brush,_=rasterize([roof,ignore],64,64,False,coverage)
    assert without_brush[25,25]==0


def test_brush_stroke_saves_reloads_and_trains(workspace):
    viewer,labeler=workspace
    opened=open_frame(labeler)
    stroke={'id':'stroke','type':'brush','label':'roof','points':[[10,10],[20,10]],'radius':3}
    saved=labeler.save(save_request(opened,polygons=[stroke]))
    reloaded=LabelingService(viewer,labeler.root).open({'frame_id':opened['frame_id']})
    assert reloaded['annotations']['polygons'][0]['type']=='brush'
    sample=build_dataset({**saved['recipe'],'size':128},split='val')[0]
    assert sample['target'][0,10,15]==1 and sample['valid'][0,10,15]
    assert not sample['valid'][0,30,30]


@pytest.mark.parametrize('stroke',[
    {'points':[[5,5]],'radius':0}, {'points':[[5,5]],'radius':3.5},
    {'points':[[float('nan'),5]],'radius':3},{'points':[[65,5]],'radius':3},
])
def test_bad_brush_strokes_are_rejected(stroke):
    with pytest.raises(ValueError):
        rasterize([{'id':'bad','type':'brush','label':'roof',**stroke}],64,64,False,np.ones((64,64),bool))


@pytest.mark.parametrize('mode',[0o777,0o770,0o700])
def test_new_annotation_artifacts_inherit_root_sharing_under_private_umask(workspace,mode):
    import os,stat
    viewer,labeler=workspace
    labeler.root.mkdir();labeler.root.chmod(mode)
    opened=open_frame(labeler)
    previous=os.umask(0o077)
    try:
        saved=labeler.save(save_request(opened))
    finally:
        os.umask(previous)
    for name in ('catalog.json','.writer.lock'):
        assert stat.S_IMODE((labeler.root/name).stat().st_mode)==mode&0o666
    for name in ('labels_path','validity_path'):
        file=Path(saved['annotations'][name])
        assert stat.S_IMODE(file.stat().st_mode)==mode&0o666
        assert stat.S_IMODE(file.parent.stat().st_mode)==mode
