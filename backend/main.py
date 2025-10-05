import modal
import os

# project name
app = modal.App("ai-music-generator")

# define image
image = (
    modal.Image.debian_slim()
    .apt_install("git")
    .pip_install_from_requirements("requirements.txt")
    .run_commands(
        [
            "git clone https://github.com/ace-step/ACE-Step.git /temp/ACE-Step",
            "cd /temp/ACE-Step && pip install .",
        ]
    )
    .env({"HF_HOME": "./.cache/huggingface"})
    .add_local_python_source("prompts")
)

# volumes
modal_volume = modal.Volume.from_name(
    "ace-step-modal", create_if_missing=True
)
hf_volume = modal.Volume.from_name(
    "qwen-hf-cache", create_if_missing=True
)

# secret
music_gen_secret = modal.Secret.from_name("music-gen-secret")


@app.function(image=image, secrets=[music_gen_secret])
def function_test():
    print('hello')
    print(os.environ['test'])


@app.cls(
    image=image,
    gpu="L40S",
    volumes={"/models": model_volume, "/.cache/huggingface": hf_volume},
    secrets=[music_gen_secret],
    scaledown_window=15
)
class MusicGenServer:
    @modal.enter()
    def load_model(self):
        from acestep.pipeline_ace_step import ACEStepPipeline
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from diffusers import AutoPipelineForText2Image
        import torch

        # Music Generation Model
        self.music_model = ACEStepPipeline(
            checkpoint_dir="/models",
            dtype="bfloat16",
            torch_compile=False,
            cpu_offload=False,
            overlapped_decode=overlapped_decode
        )

        # Large Language Model
        model_id = "Qwen/Qwen2-7B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        self.llm_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
            cache_dir=".cache/huggingface"
        )

        # Stable Diffusion Model (thumbnail generation)
        self.image_pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16", cache_dir=".cache/huggingface")
        self.image_pipe.to("cuda")


@app.local_entrypoint()
def main():
    function_test.remote()
