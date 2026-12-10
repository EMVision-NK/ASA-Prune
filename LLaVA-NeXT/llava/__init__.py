def __getattr__(name):
    if name == "LlavaQwenForCausalLM":
        from .model import LlavaQwenForCausalLM

        return LlavaQwenForCausalLM
    raise AttributeError(name)
