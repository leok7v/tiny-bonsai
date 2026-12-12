CC     = clang
CFLAGS = -std=c11 -O3 -march=native -ffp-contract=fast -Wall -Wextra \
         -D_GNU_SOURCE
REPO   = prism-ml/Ternary-Bonsai-2-2B-gguf
MODEL  = Ternary-Bonsai-2-2B-PTQ1_0.gguf
HOME_HF = $(HOME)/huggingface.co/$(REPO)
BUNDLE = io.github.leok7v.bonsai
APP    = tmp/ios/Build/Products/Release-iphoneos/Bonsai.app
DEVICE = $(shell xcrun devicectl list devices | grep 'available (paired)' | \
           grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1)
DEPTHS = 0,512,1024,2048,4096
ICONS  = tmp/Assets.xcassets/AppIcon.appiconset

bonsai: bonsai.c bonsai.h
	$(CC) $(CFLAGS) -DBONSAI_FLAGS='"$(CFLAGS)"' -o $@ bonsai.c -lm -lpthread

$(MODEL):
	curl -fL --retry 5 -C - -o $@ \
	    https://huggingface.co/$(REPO)/resolve/main/$@
	mkdir -p $(HOME_HF)
	ln -f $@ $(HOME_HF)/$@

bonsai-app: bonsai.swift bonsai.c bonsai.h
	mkdir -p tmp
	$(CC) $(CFLAGS) -DNO_MAIN -c -o tmp/bonsai.o bonsai.c
	swiftc -O -swift-version 5 -parse-as-library -import-objc-header \
	    bonsai.h bonsai.swift tmp/bonsai.o -o $@

run: bonsai $(MODEL)
	(sleep 1 && open http://127.0.0.1:8080) &
	./bonsai $(MODEL)

mac: bonsai-app $(MODEL)
	./bonsai-app

ios: bonsai.c bonsai.h bonsai.swift project.yml icon.png $(MODEL)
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
	    -derivedDataPath tmp/ios -allowProvisioningUpdates -quiet build
	xcrun devicectl device install app --device $(DEVICE) $(APP)
	xcrun devicectl device process launch --device $(DEVICE) \
	    --terminate-existing $(BUNDLE)

ios-ladder: ios
	xcrun devicectl device process launch --device $(DEVICE) --console \
	    --terminate-existing $(BUNDLE) --ladder $(DEPTHS)

clean:
	rm -rf bonsai bonsai-app Bonsai.xcodeproj tmp/ios tmp/bonsai.o

.PHONY: run mac ios ios-ladder clean
