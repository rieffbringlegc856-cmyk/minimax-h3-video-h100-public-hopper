# Freeze the November build, including the comfy_kitchen typing fix.
FROM sheman856/minimax-h3-h100@sha256:7b3fb0fe232022c3c0bcccc139c5c03117030adbafe088361130dfc533c51978
WORKDIR /workspace/ComfyUI
COPY minimax_s3_loader.py custom_nodes/MiniMax_S3_Loader/__init__.py
COPY minimax_api_ready.json rp_handler.py start.sh ./
# Only move the placeholder directory inside this build layer. Never edit the volume.
RUN dos2unix start.sh && chmod +x start.sh && bash -n start.sh && \
    mv models models.image-defaults && ln -s /runpod-volume/ComfyUI/models models && \
    python -m py_compile rp_handler.py custom_nodes/MiniMax_S3_Loader/__init__.py
CMD ["/workspace/ComfyUI/start.sh"]
