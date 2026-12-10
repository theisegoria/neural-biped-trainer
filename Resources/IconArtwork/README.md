# Neural Biped Studio icon

The editable production source is `../NeuralBipedStudio.icon`. Its foreground is a transparent OpenAI-generated biped; Icon Composer supplies the background, material, shadow, scale, and appearance treatments.

## Artwork provenance

- Generated 11 December 2026 using the official OpenAI Images API.
- Model: `gpt-image-2.6-sunburst`, quality `high`, size `1024x1024`, PNG, transparent background.
- Latest detailed-work model verified against https://developers.openai.com/api/docs/models/gpt-image-2.6-sunburst.
- Complete generation prompt: `prompt.txt`.
- Unmodified generated master: `Biped-Sunburst.png`; the production document includes its own copy under `Assets/`.

## Native assembly

Imported the master as a new image layer through Icon Composer using Computer, removed the placeholder Walker layer, and named the foreground `Stride`. The final document uses 82% scale, a dark petrol automatic gradient, 25% layer-color shadow and native specular rendering. The monochrome appearance uses System Light fill for a crisp silhouette at small sizes.

`Previews/` contains Icon Composer's six 1024-point exports for its shared “iOS, macOS” platform: Default, Dark, Clear Light, Clear Dark, Tinted Light, and Tinted Dark. Composer uses “iOS” in these shared-platform export filenames. These exports document the final appearances.

## Packaging and validation

Both `Scripts/make-app.sh` and the Xcode resources build phase compile `Resources/NeuralBipedStudio.icon` as app icon `NeuralBipedStudio`.

Validated using Apple's `actool` for macOS with deployment target 27.0. It produced `Assets.car`, `NeuralBipedStudio.icns`, and the partial Info.plist successfully. Catalog inspection includes Aqua, DarkAqua, and Tintable renditions. The native `.icns` was decoded for small-size review; the complete modern icon is in `Assets.car`.
