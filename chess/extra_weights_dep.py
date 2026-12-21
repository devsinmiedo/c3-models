Import("env")

# weights.S embeds model/weights.bin with .incbin. PlatformIO does not
# treat that file as a dependency, so a weights-only change would upload
# a stale firmware unless the object file is rebuilt.
env.Depends("$BUILD_DIR/src/weights.S.o", "model/weights.bin")
