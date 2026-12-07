"""Two-image landmark picker built with Streamlit Components v2."""
import base64
import cv2
import streamlit as st


HTML = """
<div class="picker">
  <div><div>CAD — choose a point</div><canvas id="cad" aria-label="CAD landmark picker"></canvas></div>
  <div><div>Reference — choose the matching point</div><canvas id="ref" aria-label="Reference landmark picker"></canvas></div>
</div>
<p id="status" role="status">Click the CAD image, then the matching point in the reference image.</p>
"""
CSS = """
.picker { display:flex; flex-wrap:wrap; gap:12px; }
.picker > div { flex: 1 1 300px; min-width: 0; }
canvas { width:100%; height:auto; cursor:crosshair; border:1px solid var(--st-border-color); }
"""
JS = """
export default function({data, parentElement, setTriggerValue}) {
  const canvases = [parentElement.querySelector('#cad'), parentElement.querySelector('#ref')];
  const status = parentElement.querySelector('#status');
  let pending = null;
  canvases.forEach((canvas, side) => {
    const image = new Image();
    image.onload = () => {
      canvas.width = image.width; canvas.height = image.height;
      const ctx = canvas.getContext('2d'); ctx.drawImage(image,0,0);
      for (const pair of data.pairs) {
        const p = side === 0 ? pair.cad : pair.real;
        const dims = side === 0 ? data.cad_dims : data.ref_dims;
        const x=p[0]*canvas.width/dims[0], y=p[1]*canvas.height/dims[1];
        ctx.strokeStyle='#ffbd2e';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.stroke();
      }
    };
    image.src = side === 0 ? data.cad_image : data.ref_image;
    canvas.onclick = (event) => {
      const rect=canvas.getBoundingClientRect();
      const dims=side===0 ? data.cad_dims : data.ref_dims;
      const p=[Math.min(dims[0]-1,Math.max(0,Math.round((event.clientX-rect.left)/rect.width*dims[0]))),
               Math.min(dims[1]-1,Math.max(0,Math.round((event.clientY-rect.top)/rect.height*dims[1])))];
      if (side===0) {pending=p;status.textContent=`CAD point ${p[0]}, ${p[1]}; now choose reference point.`;}
      else if (pending) {setTriggerValue('pair',{cad:pending,real:p}); pending=null;}
      else {status.textContent='Choose the CAD point first.';}
    };
  });
}
"""

_PICKER = st.components.v2.component('cadinspect_landmark_picker', html=HTML, css=CSS, js=JS)


def image_data(image):
    h,w=image.shape[:2]; factor=min(1.,900/max(h,w))
    preview=cv2.resize(image,None,fx=factor,fy=factor) if factor < 1 else image
    ok, encoded=cv2.imencode('.jpg',preview,[cv2.IMWRITE_JPEG_QUALITY,85])
    if not ok: raise ValueError('Cannot prepare landmark preview')
    return 'data:image/jpeg;base64,'+base64.b64encode(encoded).decode('ascii')


def landmark_picker(cad, reference, pairs, key):
    return _PICKER(key=key, data={'cad_image':image_data(cad),'ref_image':image_data(reference),
                                 'cad_dims':[cad.shape[1],cad.shape[0]],
                                 'ref_dims':[reference.shape[1],reference.shape[0]],'pairs':pairs},
                   on_pair_change=lambda: None)


REGION_HTML = """
<canvas id="region" aria-label="Reference image region selector. Drag from one corner to the other. Keyboard controls are provided below the image."></canvas>
<p role="status" id="region-status">Drag a rectangle around the component in the reference photograph.</p>
"""
REGION_CSS = """
canvas { width:100%; height:auto; cursor:crosshair; touch-action:none; border:1px solid var(--st-border-color); }
"""
REGION_JS = """
export default function({data, parentElement, setStateValue}) {
  const canvas=parentElement.querySelector('#region');
  const status=parentElement.querySelector('#region-status');
  const image=new Image(); let start=null; let current=data.box;
  function redraw() {
    if (!image.complete || !image.naturalWidth) return;
    canvas.width=image.width; canvas.height=image.height;
    const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0);
    if(current) {
      const [x,y,w,h]=current;
      ctx.strokeStyle='#ffbd2e';ctx.lineWidth=3;
      ctx.strokeRect(x*canvas.width/data.width,y*canvas.height/data.height,
                     w*canvas.width/data.width,h*canvas.height/data.height);
    }
  }
  function point(event) {
    const r=canvas.getBoundingClientRect();
    return [Math.min(data.width,Math.max(0,Math.round((event.clientX-r.left)/r.width*data.width))),
            Math.min(data.height,Math.max(0,Math.round((event.clientY-r.top)/r.height*data.height)))];
  }
  canvas.onpointerdown=(event)=>{start=point(event);canvas.setPointerCapture(event.pointerId);};
  canvas.onpointermove=(event)=>{if(!start)return;const p=point(event);
    current=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.abs(p[0]-start[0]),Math.abs(p[1]-start[1])];redraw();};
  canvas.onpointerup=(event)=>{if(!start)return;const p=point(event);
    const box=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.abs(p[0]-start[0]),Math.abs(p[1]-start[1])];
    start=null;if(box[2]>=7 && box[3]>=7){current=box;redraw();setStateValue('box',box);
      status.textContent='Region selected. Inspect it, then explicitly approve or skip.';}
    else status.textContent='The rectangle is too small. Draw a larger region.';};
  image.onload=redraw;image.src=data.image;
}
"""
_REGION_PICKER=st.components.v2.component('cadinspect_reference_region',html=REGION_HTML,css=REGION_CSS,js=REGION_JS)


def region_picker(reference, box, key):
    """Select a rectangle in original reference pixels; selection is not approval."""
    state=st.session_state.get(key,{})
    value=state.get('box',box)
    return _REGION_PICKER(key=key,data={'image':image_data(reference),'width':reference.shape[1],
                                      'height':reference.shape[0],'box':value},
                          default={'box':value},on_box_change=lambda: None)
