import torch
from transformers import AutoProcessor, AutoModelForCausalLM
import imageio.v3 as iio
from PIL import Image
import numpy as np
import gc

def main():
    print("Iniciando Explorador de Arquitectura VLM (Inferencia Desglosada)...")
    
    # ---------------------------------------------------------
    # PASO 1: Selección del Modelo
    # NVIDIA Nemotron-Nano-VL 8B u otros VLMs como LLaVA/Mllama
    # Usaremos una referencia genérica que puedes cambiar por el 
    # identificador exacto de Hugging Face.
    # ---------------------------------------------------------
    MODEL_ID = "meta-llama/Llama-3.2-11B-Vision-Instruct" 
    # Alternativa si la VRAM es muy estricta: "llava-hf/llava-1.5-7b-hf"
    
    print(f"\n[1] Cargando Procesador (Vision Encoder & Text Tokenizer) desde {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    
    print("\n[2] Cargando el Modelo (Vision Backbone + MLP Projector + LLM) en 4-bit...")
    # Para que entre en los 8GB o 16GB de la RTX 4060 Ti, usamos cuantización de 4 bits.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
        load_in_4bit=True  # Requiere bitsandbytes instalado
    )
    
    # ---------------------------------------------------------
    # EXPLICACIÓN DEL DESGLOSE (Lo que ocurre internamente)
    # model.vision_model -> El Codificador Visual (Extrae features del frame)
    # model.multi_modal_projector -> La capa MLP que conecta Visión con Texto
    # model.language_model -> El Cerebro (El LLM base, ej. Llama o Mamba)
    # ---------------------------------------------------------
    print("\n=== ARQUITECTURA DEL MODELO ===")
    print("1. Vision Encoder:", type(getattr(model, 'vision_model', 'N/A')))
    print("2. MLP Projector:", type(getattr(model, 'multi_modal_projector', 'N/A')))
    print("3. Language Model:", type(getattr(model, 'language_model', 'N/A')))
    print("===============================\n")

    # ---------------------------------------------------------
    # PASO 3: Ingesta de Datos (Lectura de Video sin OpenCV)
    # ---------------------------------------------------------
    print("[3] Simulando ingesta de un video...")
    # Creamos un frame dummy para la prueba de concepto, ya que no tenemos un video real en data/input aún
    # En un caso real:
    # frames = iio.imread('data/input/video.mp4', plugin='pyav')
    # frame_rgb = frames[0]
    
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    image = Image.fromarray(dummy_frame)
    
    # ---------------------------------------------------------
    # PASO 4: Preparación de Inputs (Texto + Imagen)
    # ---------------------------------------------------------
    prompt = "<|image|><|begin_of_text|>Describe el comportamiento de la persona en esta imagen. ¿Está corriendo, sentada o cayéndose?"
    
    print("[4] Procesando frame por el Vision Encoder y Tokenizer...")
    inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")
    
    # ---------------------------------------------------------
    # PASO 5: Inferencia (Pasando por el LLM)
    # ---------------------------------------------------------
    print("[5] Generando respuesta del modelo de lenguaje...")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False
        )
    
    decoded_output = processor.decode(output[0], skip_special_tokens=True)
    print("\n=== RESPUESTA DEL MODELO ===")
    print(decoded_output)
    print("============================\n")

    print("Limpiando memoria de la GPU...")
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
