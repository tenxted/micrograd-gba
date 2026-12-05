# One directory under games/ per syllabus part. Each game's Makefile must
# provide all, gba, host, wasm, test, and clean, and write dist/<name>.gba.
# `make gba` builds every game and copies those ROMs into dist/ for a release.
GAMES := 01-micrograd 02-makemore 03-activations 04-wavenet 05-gpt

.PHONY: all gba host wasm test clean collect $(GAMES)

all:
	@set -e; for g in $(GAMES); do $(MAKE) -C games/$$g $@; done
	$(MAKE) collect

gba:
	@set -e; for g in $(GAMES); do $(MAKE) -C games/$$g $@; done
	$(MAKE) collect

host wasm test clean:
	@set -e; for g in $(GAMES); do $(MAKE) -C games/$$g $@; done

collect:
	@mkdir -p dist
	@rm -f dist/*.gba
	@set -e; for g in $(GAMES); do cp games/$$g/dist/*.gba dist/; done
	@ls -l dist/*.gba

$(GAMES):
	$(MAKE) -C games/$@
