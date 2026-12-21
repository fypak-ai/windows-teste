"""GNM Prediction completo: foto -> parâmetros 3D (GMR) -> cabeça OBJ/GLB/PNG.

    .venv/bin/python predicao_gmr.py [imagem.jpg] [prefixo_saida]

Etapas: GLR edge_xxs (33 MB) acha o rosto, GMR vit_large (1,87 GB) prevê
identidade (253) + expressão (383) + pose, GNM Head gera a malha.
Precisa de RAM livre de sobra pro GMR (não roda bem na VM do Desktop).
"""

import os
import sys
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

# O from_remote do GNM Head aponta pra huggingface.co/google/gnm-4 (401);
# os pesos públicos são google/gnm-v4. Garante o arquivo no cache antes.
cache = os.path.expanduser("~/.cache/gnm/models/v4_0/gnm_head.npz")
if not os.path.exists(cache):
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    url = "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz"
    print(f"baixando pesos do GNM Head de {url}")
    urllib.request.urlretrieve(url, cache)

image = np.asarray(Image.open(imagem_path).convert("RGB"), dtype=np.uint8)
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
print(f"rosto detectado: confianca={boxes[0].confidence:.3f} caixa={boxes[0]}")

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
print(f"identity={identity.shape} norma={np.linalg.norm(identity):.2f} "
      f"max|.|={np.abs(identity).max():.2f}")
print(f"expression={expression.shape} norma={np.linalg.norm(expression):.2f} "
      f"max|.|={np.abs(expression).max():.2f}")
print(f"rotations={rotations.shape} translation={translation}")

gnm_model = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
)
faces = np.asarray(gnm_model.triangles)
vertices = gnm_model(
    identity=identity, expression=expression,
    rotations=rotations, translation=translation,
)
vertices_neutra = gnm_model(
    identity=identity, expression=expression,
    rotations=np.zeros_like(rotations), translation=np.zeros(3),
)
print(f"vertices={vertices.shape} faces={faces.shape}")

for nome, verts in [(prefixo, vertices), (f"{prefixo}_neutra", vertices_neutra)]:
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.export(f"{nome}.obj")
    mesh.export(f"{nome}.glb")
    print(f"exportado: {nome}.obj e {nome}.glb")

np.savez(
    f"{prefixo}_parametros.npz",
    identity=identity, expression=expression,
    rotations=rotations, translation=translation,
)
print(f"exportado: {prefixo}_parametros.npz")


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


# Foto original + cabeça neutra de frente e de lado, lado a lado.
foto = Image.open(imagem_path).convert("RGB")
foto.thumbnail((480, 640))
painel = Image.new("RGB", (480 + 1280, 640), (18, 20, 28))
painel.paste(foto, ((480 - foto.width) // 2, (640 - foto.height) // 2))
painel.paste(render(vertices_neutra, faces, 0, 1, 2), (480, 0))
painel.paste(
    render(vertices_neutra, faces, 2, 1, 0, luz=(-0.35, 0.55, -0.76)),
    (480 + 640, 0),
)
painel.save(f"{prefixo}.png")
print(f"exportado: {prefixo}.png (foto + frente + lado)")
