{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
    in
    {
      devShells.x86_64-linux.default = pkgs.mkShell {
        packages = [ pkgs.uv pkgs.python312 ];
        # torch and triton need the NVIDIA driver libs. faster-whisper (ctranslate2) needs
        # CUDA 12 cuBLAS, but vllm's torch is CUDA 13, so cuBLAS 12 comes from its own wheel.
        shellHook = ''
          NV="$(git rev-parse --show-toplevel)/.venv/lib/python3.12/site-packages/nvidia"
          export LD_LIBRARY_PATH="$NV/cublas/lib:$NV/cudnn/lib:/run/opengl-driver/lib:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export TRITON_LIBCUDA_PATH=/run/opengl-driver/lib
          export UV_PYTHON_DOWNLOADS=never
          export SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
        '';
      };
    };
}
