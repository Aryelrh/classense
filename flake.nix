{
  description = "classense - emotion recognition for classroom research";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};

        # Solo lo que nixpkgs maneja bien y tiene binary cache confiable.
        # torch / torchaudio / deepface van por pip (wheels binarios de PyPI).
        pythonEnv = pkgs.python312.withPackages (ps: with ps; [
          opencv4
          librosa
          speechrecognition
          pyaudio
          pillow
          sqlalchemy
          pandas
          matplotlib
          seaborn
          jinja2
          numpy
          python-dotenv
          loguru
          click
          pip
          jupyter
          ipykernel
          pytest
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          name = "classense";

          packages = [
            pythonEnv
            pkgs.tk
            pkgs.libGL
            pkgs.libGLU
            pkgs.glib
            pkgs.portaudio
            pkgs.ffmpeg
            pkgs.stdenv.cc.cc.lib
            pkgs.git
            pkgs.ruff
          ];

          shellHook = ''
            export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [
              pkgs.tk
              pkgs.libGL
              pkgs.libGLU
              pkgs.glib
              pkgs.portaudio
              pkgs.stdenv.cc.cc.lib
            ]}:$LD_LIBRARY_PATH"

            export PYTHONPATH="$PWD:$PYTHONPATH"

            VENV_DIR="$PWD/.venv"
            if [ ! -d "$VENV_DIR" ]; then
              echo "classense: creando venv..."
              python -m venv --system-site-packages "$VENV_DIR"
            fi
            source "$VENV_DIR/bin/activate"

            MISSING=""
            python -c "import torch"        2>/dev/null || MISSING="$MISSING torch torchaudio"
            python -c "import transformers" 2>/dev/null || MISSING="$MISSING transformers"
            python -c "import deepface"     2>/dev/null || MISSING="$MISSING deepface"
            python -c "import tf_keras"     2>/dev/null || MISSING="$MISSING tf-keras"

            if [ -n "$MISSING" ]; then
              echo "classense: instalando via pip:$MISSING"
              pip install --quiet $MISSING
            fi

            echo ""
            echo "  classense dev environment ready"
            echo "  Python  : $(python --version)"
            echo "  torch   : $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'no instalado')"
            echo "  deepface: $(python -c 'import deepface; print(deepface.__version__)' 2>/dev/null || echo 'no instalado')"
            echo ""
          '';
        };
      });

}
