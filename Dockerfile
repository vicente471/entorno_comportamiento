FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

# Evitar prompts interactivos durante la instalación
ENV DEBIAN_FRONTEND=noninteractive

# Instalar ffmpeg para manejar video con imageio
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Establecer directorio de trabajo
WORKDIR /app

# Copiar el archivo de requerimientos e instalar
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Mantener el contenedor activo para que podamos interactuar con él
CMD ["tail", "-f", "/dev/null"]
