CARGO ?= cargo
CARGO_FLAGS ?= --locked

# Release builds always unset Ohm's RUSTFLAGS/CARGO_BUILD_BUILD_DIR overrides so Cargo
# reads .cargo/config.toml verbatim, even when invoked recursively or from an Ohm shell.
DIST_CARGO_ENV := env -u RUSTUP_TOOLCHAIN -u RUSTFLAGS -u CARGO_BUILD_BUILD_DIR
# Auto-wire Ohm's shared build directory and bundled wild linker on Linux x86_64 ONLY for
# pure local development goals. Stock Rust, empty goals, and release builds stay untouched.
OHM_DEV_GOALS := check fmt fmt-check fmt-fix lint ast-grep test discover sim
ifeq ($(RUSTUP_TOOLCHAIN),ohm)
ifneq ($(strip $(MAKECMDGOALS)),)
ifeq ($(filter-out $(OHM_DEV_GOALS),$(MAKECMDGOALS)),)
export CARGO_BUILD_BUILD_DIR ?= $(HOME)/.cache/ohm-build-dir
ifeq ($(shell uname -s)-$(shell uname -m),Linux-x86_64)
export RUSTFLAGS :=
endif
endif
endif
endif

.PHONY: check fmt fmt-check fmt-fix lint ast-grep file-sizes test-scripts test discover sim release install

check: fmt-check lint ast-grep file-sizes test-scripts test

fmt:
	$(CARGO) fmt --all -- --check

fmt-check: fmt

fmt-fix:
	$(CARGO) fmt --all

lint:
	$(CARGO) clippy $(CARGO_FLAGS) --all-targets -- -D warnings

ast-grep:
	bash scripts/ast-grep.sh

file-sizes:
	python3 -I -B scripts/check-file-sizes.py

test-scripts:
	python3 -I -B scripts/test_release_catalog.py
	uv run --no-project --python 3.14 --with numpy --with scipy --with matplotlib --with loguru --with pytest pytest -q scripts/test_audio_quality_eval.py
	uv run --no-project --python 3.14 --with numpy --with matplotlib --with loguru --with pytest pytest -q scripts/test_resource_budget_eval.py

test:
	$(CARGO) nextest run $(CARGO_FLAGS) --no-tests=fail
	$(CARGO) test $(CARGO_FLAGS) --doc

discover:
	$(CARGO) run $(CARGO_FLAGS) --bin io-fabric -- discover

sim:
	$(CARGO) run $(CARGO_FLAGS) --bin io-fabric -- sim

ifeq ($(shell uname -s),Linux)
ifeq ($(shell pkg-config --exists libpipewire-0.3 2>/dev/null && echo yes),yes)
RELEASE_FEATURES ?= --features pipewire-native
endif
endif

release:
	$(DIST_CARGO_ENV) $(CARGO) build --release $(CARGO_FLAGS) $(RELEASE_FEATURES) --bin io-fabric

install: release
	mkdir -p "$(HOME)/.local/bin"
	ln -sf "$(CURDIR)/target/release/io-fabric" "$(HOME)/.local/bin/io-fabric"
	"$(HOME)/.local/bin/io-fabric" --version
	@pkg_version="$$(awk -F'"' '/^version = /{print $$2; exit}' Cargo.toml)" && \
	git_sha="$$(git rev-parse --short HEAD 2>/dev/null || echo dev)" && \
	python3 -I scripts/write-component-receipt.py \
		io-fabric "$$pkg_version" "$$git_sha" local true "$(HOME)/.local/bin/io-fabric" ""
