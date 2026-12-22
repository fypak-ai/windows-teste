"""GNM Prediction completo: foto -> GMR -> Fitter (refino) -> cabeça 3D.

    python predicao_gmr.py [imagem.jpg] [prefixo_saida]

Etapas oficiais (gnm/prediction/examples/fit_gnm_to_image.py):
GLR edge_xxs acha o rosto e os landmarks, GMR vit_large prevê identidade
(253) + expressão (383) + pose, PnP inicializa a câmera e o
FirstOrderFitter (preset single_image) refina os parâmetros contra os
landmarks da foto — é esse refino que faz o rosto parecer a foto, em vez
da previsão direta genérica do GMR. Se o Fitter falhar, cai para a
previsão direta e registra no log, sem quebrar a geração.

Saídas (mesmos nomes de sempre + extras):
  {prefixo}.png/.obj/.glb, {prefixo}_neutra.obj/.glb,
  {prefixo}_parametros.npz, {prefixo}_foto.jpg (foto usada, recortada
  no rosto quando ele é pequeno no quadro), {prefixo}_info.json
  (refinamento aplicado ou não) e {prefixo}_antes.png (previsão direta,
  para comparar).
"""

import dataclasses
import json
import os
import sys
import time
import traceback
import urllib.request

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy

imagem_path = sys.argv[1] if len(sys.argv) > 1 else (
    "gnm/prediction/fitter/sample_data/single_image/image_01.jpg"
)
prefixo = sys.argv[2] if len(sys.argv) > 2 else "cabeca_reconstruida"
FITTER_STEPS = int(os.environ.get("GNM_FITTER_STEPS", "1000"))

# O from_remote do GNM Head aponta pra huggingface.co/google/gnm-4 (401);
# os pesos públicos são google/gnm-v4. Garante o arquivo no cache antes.
cache = os.path.expanduser("~/.cache/gnm/models/v4_0/gnm_head.npz")
if not os.path.exists(cache):
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    url = "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz"
    print(f"baixando pesos do GNM Head de {url}")
    urllib.request.urlretrieve(url, cache)

foto_original = Image.open(imagem_path).convert("RGB")
image = np.asarray(foto_original, dtype=np.uint8)
height, width = image.shape[:2]
print(f"imagem: {imagem_path} {width}x{height}")

landmark_model = landmarks.LandmarkModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.LandmarkModelPreset.EDGE_XXS,
)
detector = iterative_detector.IterativeDetector(model=landmark_model)
boxes = detector.predict_from_image(image)
if not boxes:
    raise SystemExit("nenhum rosto detectado na imagem")
box = boxes[0]
print(f"rosto detectado: confianca={box.confidence:.3f} caixa={box}")

# Rosto pequeno no quadro (upload de longe) piora a identidade: recorta
# um quadrado ao redor do rosto, com margem, antes de GMR/Fitter.
foto_usada = foto_original
recortou = False
box_w, box_h = float(box.size[0]), float(box.size[1])
if box_w < 0.5 * width:
    # Retangulo ao redor do rosto (largura x1.9, altura x1.45): zoom de
    # verdade no rosto, sem virar o quadro inteiro quando ele e pequeno.
    rec_w = min(width, box_w * 1.9)
    rec_h = min(height, box_h * 1.45)
    cx = float(box.top_left[0]) + box_w / 2
    cy = float(box.top_left[1]) + box_h / 2
    x0 = int(min(max(cx - rec_w / 2, 0), max(width - rec_w, 0)))
    y0 = int(min(max(cy - rec_h / 2, 0), max(height - rec_h, 0)))
    foto_usada = foto_original.crop(
        (x0, y0, int(min(x0 + rec_w, width)), int(min(y0 + rec_h, height)))
    )
    recortou = True
    print(f"rosto pequeno no quadro: recorte {foto_usada.width}x"
          f"{foto_usada.height} ao redor do rosto")
if max(foto_usada.size) != 640:
    escala = 640 / max(foto_usada.size)
    foto_usada = foto_usada.resize(
        (max(1, round(foto_usada.width * escala)),
         max(1, round(foto_usada.height * escala))),
        Image.Resampling.LANCZOS,
    )
foto_usada.save(f"{prefixo}_foto.jpg", quality=90)
entrada_fitter = f"{prefixo}_entrada.jpg"
foto_usada.save(entrada_fitter, quality=95)
image = np.asarray(foto_usada, dtype=np.uint8)
height, width = image.shape[:2]
print(f"foto usada: {width}x{height} recortou={recortou}")

# --- Previsão direta do GMR (base do refino e reserva se o Fitter falhar)
boxes = detector.predict_from_image(image)
if not boxes:
    raise SystemExit("nenhum rosto detectado na foto usada")
print(f"rosto na foto usada: confianca={boxes[0].confidence:.3f} "
      f"caixa={boxes[0]}")

gmr_model = gmr.GMRModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
    signature="inference_with_camera_to_image",
)
roi = gmr_model.roi_from_box(boxes[0])
intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
prediction = gmr_model.predict_from_rois(
    [image], [roi], camera_to_image=intrinsics.crop([roi])
)
identity = np.asarray(prediction.identity[0], dtype=np.float64)
expression = np.asarray(prediction.expression[0], dtype=np.float64)
rotations = np.asarray(prediction.rotations[0], dtype=np.float64)
translation = np.asarray(prediction.translation[0], dtype=np.float64)
print(f"GMR direto: identity norma={np.linalg.norm(identity):.2f} "
      f"expression norma={np.linalg.norm(expression):.2f}")

gnm_model = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
)
faces = np.asarray(gnm_model.triangles)


def render(verts, tris, eixo_x, eixo_y, eixo_z, tamanho=640,
           luz=(0.35, 0.55, 0.76)):
    img = Image.new("RGB", (tamanho, tamanho), (18, 20, 28))
    draw = ImageDraw.Draw(img)
    v = verts[:, [eixo_x, eixo_y, eixo_z]].astype(np.float64)
    escala = (tamanho * 0.86) / max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))
    xy = np.empty_like(v[:, :2])
    xy[:, 0] = (v[:, 0] - v[:, 0].mean()) * escala + tamanho / 2
    xy[:, 1] = tamanho / 2 - (v[:, 1] - v[:, 1].mean()) * escala
    tri = v[tris]
    normais = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normais /= (np.linalg.norm(normais, axis=1, keepdims=True) + 1e-12)
    brilho = np.clip(normais @ np.array(luz), 0, 1)
    profundidade = tri[:, :, 2].mean(axis=1)
    for i in np.argsort(profundidade):
        b = 0.22 + 0.78 * brilho[i]
        cor = (int(232 * b), int(190 * b), int(168 * b))
        draw.polygon([tuple(xy[j]) for j in tris[i]], fill=cor)
    return img


def painel(foto, verts_neutra):
    foto = foto.copy()
    foto.thumbnail((480, 640))
    img = Image.new("RGB", (480 + 1280, 640), (18, 20, 28))
    img.paste(foto, ((480 - foto.width) // 2, (640 - foto.height) // 2))
    img.paste(render(verts_neutra, faces, 0, 1, 2), (480, 0))
    img.paste(
        render(verts_neutra, faces, 2, 1, 0, luz=(-0.35, 0.55, -0.76)),
        (480 + 640, 0),
    )
    return img


def neutra(ident, expr, rot):
    return gnm_model(
        identity=ident, expression=expr,
        rotations=np.zeros_like(rot), translation=np.zeros(3),
    )


# Painel "antes" (previsão direta) para comparar com o refinado.
painel(foto_usada, neutra(identity, expression, rotations)).save(
    f"{prefixo}_antes.png"
)
print(f"exportado: {prefixo}_antes.png (previsao direta, sem refino)")

# --- Refinamento oficial com Fitter (FirstOrderFitter, preset single_image)
refinamento = False
fitter_segundos = None
try:
    inicio = time.time()
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as collection_module
    from gnm.prediction.fitter import first_order_fitter
    from gnm.prediction.fitter import forward
    from gnm.prediction.fitter import parameters as parameters_module
    from gnm.prediction.fitter import sample_data_loader
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box as box_processor
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.processors import intrinsics as intrinsics_proc
    from gnm.prediction.fitter.processors import landmark_weights
    from gnm.prediction.fitter.processors import landmarks as landmarks_proc
    from gnm.prediction.fitter.processors import pipeline as pipeline_module
    from gnm.prediction.fitter.processors import pnp_initializer
    from gnm.prediction.fitter.scenarios import collection_builder
    from gnm.prediction.fitter.scenarios import presets
    from gnm.prediction.fitter.scenarios import scenario
    from gnm.shape import gnm_jax

    sample = sample_data_loader.load_sample(entrada_fitter)
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM,
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_IMAGE,
        gnm_np=gnm_np,
        image_processor=sample.image_processor,
    )
    stages = tuple(
        dataclasses.replace(
            stage,
            num_steps=FITTER_STEPS,
            learning_rate=presets.warmup_cosine_schedule(FITTER_STEPS),
        )
        for stage in presets.single_image_preset()
    )
    fitter = first_order_fitter.FirstOrderFitter(
        stages=stages,
        forward_fn=lambda parameters, collection: (
            forward.landmark_fitting_forward(
                gnm_jnp=gnm_jnp,
                parameters=parameters,
                collection=collection,
            )
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
        verbose=True,
    )
    pipeline = pipeline_module.ProcessorPipeline(
        processors=(
            builder.processors[0],
            box_processor.IndependentImageBoxProcessor(detector=detector),
            landmarks_proc.DenseLandmarksProcessor(
                model=landmark_model, refinement_steps=2
            ),
            *builder.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics_proc.IntrinsicsFromImageSizeProcessor(),
            gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
            pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
            fitter,
        )
    )
    print(f"rodando Fitter (FirstOrderFitter, {FITTER_STEPS} passos)...")
    _observations, fitted = pipeline.process(
        collection_module.Collection(),
        parameters_module.FittingParameters(),
    )
    fit_identity = np.asarray(
        fitted.gnm.identity.value, dtype=np.float64
    ).reshape(-1)
    fit_expression = np.asarray(
        fitted.gnm.expression.value, dtype=np.float64
    ).reshape(-1)
    fit_rotations = np.asarray(
        fitted.gnm.rotations.value, dtype=np.float64
    ).reshape(rotations.shape)
    fit_translation = np.asarray(
        fitted.gnm.translation.value, dtype=np.float64
    ).reshape(3)
    if not (
        np.all(np.isfinite(fit_identity))
        and np.linalg.norm(fit_identity) < 400
        and np.all(np.isfinite(fit_expression))
    ):
        raise RuntimeError(
            f"parametros refinados fora do esperado: "
            f"identity norma={np.linalg.norm(fit_identity):.2f}"
        )
    identity, expression = fit_identity, fit_expression
    rotations, translation = fit_rotations, fit_translation
    refinamento = True
    fitter_segundos = round(time.time() - inicio, 1)
    print(f"Fitter ok em {fitter_segundos}s: identity "
          f"norma={np.linalg.norm(identity):.2f} expression "
          f"norma={np.linalg.norm(expression):.2f} "
          f"translation={translation}")
except Exception:
    print("Fitter falhou; usando a previsao direta do GMR:")
    traceback.print_exc()

vertices = gnm_model(
    identity=identity, expression=expression,
    rotations=rotations, translation=translation,
)
vertices_neutra = neutra(identity, expression, rotations)
print(f"vertices={vertices.shape} faces={faces.shape} "
      f"refinamento={refinamento}")

for nome, verts in [(prefixo, vertices), (f"{prefixo}_neutra", vertices_neutra)]:
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.export(f"{nome}.obj")
    mesh.export(f"{nome}.glb")
    print(f"exportado: {nome}.obj e {nome}.glb")

np.savez(
    f"{prefixo}_parametros.npz",
    identity=identity, expression=expression,
    rotations=rotations, translation=translation,
    refinamento=np.array(refinamento),
)
print(f"exportado: {prefixo}_parametros.npz")

painel(foto_usada, vertices_neutra).save(f"{prefixo}.png")
print(f"exportado: {prefixo}.png (foto + frente + lado)")

with open(f"{prefixo}_info.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "refinamento_fitter": refinamento,
            "fitter_passos": FITTER_STEPS if refinamento else 0,
            "fitter_segundos": fitter_segundos,
            "recorte_rosto": recortou,
            "foto_usada": f"{prefixo}_foto.jpg",
        },
        f,
        ensure_ascii=False,
    )
print(f"exportado: {prefixo}_info.json refinamento={refinamento}")
