CC     = clang
CFLAGS = -std=c11 -O3 -march=native -ffp-contract=fast -Wall -Wextra \
         -Wpedantic -D_GNU_SOURCE $(FLAGS)
LIBS   = -lm -lpthread
ifeq ($(shell uname),Darwin)
FLAGS ?= -DBLAS
LIBS  += -framework Accelerate
endif
REPO   = prism-ml/Ternary-Bonsai-2-2B-gguf
MODEL  = Ternary-Bonsai-2-2B-PTQ1_0.gguf
HOME_HF = $(HOME)/huggingface.co/$(REPO)
BUNDLE = io.github.leok7v.bonsai
APP    = tmp/ios/Build/Products/Release-iphoneos/Bonsai.app
DEVICE ?= $(shell xcrun devicectl list devices | \
           grep -E 'connected|available \(paired\)' | \
           grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1)
ICONS  = tmp/Assets.xcassets/AppIcon.appiconset
IDLE   = 90
DEPTHS = 0

bonsai: bonsai.c bonsai.h
	$(CC) $(CFLAGS) -DBONSAI_FLAGS='"$(CFLAGS)"' -o $@ bonsai.c $(LIBS)

$(MODEL):
	curl -fL --retry 5 -C - -o $@ \
	    https://huggingface.co/$(REPO)/resolve/main/$@
	mkdir -p $(HOME_HF)
	ln -f $@ $(HOME_HF)/$@

tests: tests.c words.h bonsai.c bonsai.h
	$(CC) $(CFLAGS) -o $@ tests.c $(LIBS)

test: tests $(MODEL)
	mkdir -p tmp
	./tests $(MODEL)

test-full: tests $(MODEL)
	mkdir -p tmp
	./tests $(MODEL) --full

bonsai-app: bonsai.swift bonsai.c bonsai.h
	mkdir -p tmp
	$(CC) $(CFLAGS) -DNO_MAIN -c -o tmp/bonsai.o bonsai.c
	swiftc -O -swift-version 5 -parse-as-library -import-objc-header \
	    bonsai.h bonsai.swift tmp/bonsai.o -o $@ $(LIBS)

run: bonsai $(MODEL)
	(sleep 1 && open http://127.0.0.1:8080) &
	./bonsai $(MODEL)

CHAT = curl -s --retry 30 --retry-connrefused --retry-delay 1 \
       http://127.0.0.1:8099/v1/chat/completions -d
ASK  = {"role":"user","content":"What is the capital of France?"}
SAID = {"role":"assistant","content":"The capital of France is **Paris**."}
MORE = {"role":"user","content":"And of Germany?"}
SUM  = {"messages":[{"role":"user","content":"2+2="}],"temperature":0}
CITY = Paris

check: bonsai $(MODEL)
	mkdir -p tmp
	./bonsai $(MODEL) --port 8099 > tmp/check.log 2>&1 & pid=$$!; \
	$(CHAT) '$(SUM)' | grep -q '\*\*4\*\*' && \
	$(CHAT) '{"messages":[$(ASK)],"temperature":0}' | grep -q $(CITY) && \
	$(CHAT) '{"messages":[$(ASK),$(SAID),$(MORE)],"temperature":0}' | \
	    grep -q Berlin; status=$$?; kill $$pid; \
	echo "check: $$( [ $$status = 0 ] && echo pass || echo FAIL )"; \
	exit $$status

mac: bonsai-app $(MODEL)
	./bonsai-app

install: bonsai.c bonsai.h bonsai.swift project.yml icon.png $(MODEL)
	mkdir -p $(ICONS)
	cp icon.png $(ICONS)
	printf '%s' '{"images":[{"filename":"icon.png","idiom":"universal",' \
	    '"platform":"ios","size":"1024x1024"}],' \
	    '"info":{"author":"xcode","version":1}}' > $(ICONS)/Contents.json
	printf '{"info":{"author":"xcode","version":1}}' \
	    > tmp/Assets.xcassets/Contents.json
	xcodegen generate --quiet
	xcodebuild -project Bonsai.xcodeproj -scheme Bonsai \
	    -configuration Release -destination generic/platform=iOS \
	    -derivedDataPath tmp/ios -allowProvisioningUpdates -quiet \
	    FLAGS='$(FLAGS)' build
	xcrun devicectl device install app --device $(DEVICE) $(APP)

ios: install
	xcrun devicectl device process launch --device $(DEVICE) \
	    --terminate-existing $(BUNDLE)

bench: install
	xcrun devicectl device process launch --device $(DEVICE) --console \
	    --terminate-existing $(BUNDLE) --bench $(IDLE) $(DEPTHS)

clean:
	rm -rf bonsai bonsai-app tests Bonsai.xcodeproj tmp/ios tmp/bonsai.o

.PHONY: run test test-full check mac install ios bench clean
