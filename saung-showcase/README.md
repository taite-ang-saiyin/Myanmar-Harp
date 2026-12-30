# Saung Showcase

A standalone exhibition of two faculty projects about Myanmar’s saung-gauk. The Faculty of Computer Science section introduces the Myanmar Harp Analyzer, shows its results and links to its homepage. The second project has a dedicated section with a harp detail and a pending website link.

## Explore the exhibition

- Hover over the harp or hold a finger on it to magnify the carving and strings. On wider screens, drag the glass selection across the navigation and release it on a section. Each link also works with a click or the keyboard.
- Select the plus signs on the harp to learn about its neck, strings and soundbox. **Listen** plays the performance audio. **Watch demo** opens the ten-second annotated clip.
- Drag the divider or use the arrow keys to compare the original frame with the analyzer overlay. Home and End show either image on its own.
- In **Website tour**, select a step or use the arrows to see the upload screen, timeline and analysis details. Open any screenshot and select **Full size** to read it at its original resolution. Press Escape to close the preview.
- **Team** credits the five contributors listed on the main website. **Partner project** leads to the second faculty’s introduction.

## Preview

Open [public/index.html](public/index.html) directly or run `npm start` in this folder with Node.js 18 or later. The preview server listens at [127.0.0.1:8081](http://127.0.0.1:8081/). Run `npm test` to check the page, assets, video seeking and server boundaries. No package installation or build is required.

The showcase needs no connection to the analyzer for playback. The **Visit website** link needs a running main site. In the full Myanmar-Harp repository, run `./launch-local.ps1 -Showcase -Open` from the repository root in PowerShell to start the showcase, the main website and its API.

## Set the destinations

- **Faculty of Computer Science** — The link with `id="main-website"` in [public/index.html](public/index.html) points to `http://127.0.0.1:8080/`. Replace its `href` with the real homepage URL before sharing the site with visitors on other computers. The tour previews, demo and team link use that same setting.
- **Partner faculty** — Fill in the `partner` object at the top of [public/showcase.js](public/showcase.js). The `faculty`, `project` and `description` fields control the displayed introduction. A complete HTTP or HTTPS address in `website` enables **Visit website** in the partner section and in the image preview. A blank or invalid address keeps the destination inactive.

For independent hosting, publish the contents of `public/` together with their existing directory structure. The preview server, tests and this guide can stay on your computer.

Both sites use the same styles, optical filters and motion code in [public/liquid](public/liquid/). The React build imports these files directly. Keep the two directories together when building the main website. The static showcase works on its own. Reduced motion disables the magnifier and spring effects.

## Media and credits

- [analysis.mp4](public/assets/analysis.mp4) shows the analyzer’s tracking overlay on the main site’s sample performance, `intro-burmese-harp.mp4`. The **Listen** button plays the same clip’s audio. The overlay illustrates estimated positions and makes no claim about accuracy. The showcase includes no videos from the private Dataset folder.
- [Original](public/assets/original.webp) and [analyzed](public/assets/tracked.webp) show frame 203, about 8.46 seconds into the 24 fps sample. The analyzer recorded 14 possible touches in 240 frames, including a possible left-thumb touch on string 16 at this frame. It confirmed zero plucks. Its 17 audio-based estimates are provisional.
- The tour uses screenshots of the main site. The timeline and details screens show the saved result for the public sample. If you change the sample, update both comparison images, the demo, the poster, the screenshots and the sample figures together.
- The header and footer use the [University of Information Technology logo](https://www.uit.edu.mm/wp-content/uploads/2020/04/UIT-Logo-big.png) from [UIT](https://www.uit.edu.mm/), stored locally as [uit.png](public/assets/uit.png). The harp favicon comes from the main site. Local copies of [DM Sans](public/assets/fonts/DM-Sans-LICENSE.txt) and [Cormorant Garamond](public/assets/fonts/Cormorant-Garamond-LICENSE.txt) include their font licenses.

## Harp artwork

Built-in ImageGen removed the original uneven strings from the main site’s Bagan artwork for the [showcase backdrop](public/assets/saung-bagan.webp). The 16 strings are drawn separately in [index.html](public/index.html). They share the 1672 × 941 coordinate system of the background so both ends stay aligned at every screen size. The lighter and darker strokes use the same paths.

<details>
<summary>Bagan hero edit prompt</summary>

This is a technical photo retouch of the provided 16:9 website hero image. Produce an unstrung instrument background plate for a separate precise web string layer. The ONLY edit is to remove every single diagonal harp string and their ghost strokes completely from the open space between the neck and soundbox. Leave the entire window between the curved neck and soundboard empty, with just the continuous soft, distant Bagan landscape and luminous sky visible through it. No wires, no filaments, no diagonal streaks, no faint string remnants. Retain the tiny attachment points along the lower edge and the brass tuning pegs on the neck. Preserve the whole original image exactly otherwise: same instrument silhouette, red lacquer, gold carving, red tassels, wood, ivory cloth, foliage, sunlight, temples, river, mist, camera, aspect ratio, scale and framing. Keep the full instrument on the RIGHT at the same size and position. Preserve the open LEFT half. No text or symbols. This is the intermediate unstrung background for the website. Do not add strings.

</details>

Built-in ImageGen created [gilded-saung.webp](public/assets/gilded-saung.webp) from the supplied saung-gauk reference photograph. The image illustrates the instrument while the other faculty’s project information is pending.

<details>
<summary>Image generation prompt</summary>

Create a new fine art photograph in horizontal widescreen 16:9, edge to edge with no borders, for the second image of a university exhibition pairing two Burmese harp projects. Use the supplied saung-gauk reference as the exact physical instrument. Preserve its design, proportions, fine diagonal strings, red vermilion soundboard, engraved gilded rim, black lacquer body, high slender curved polished wooden neck on the right, tightly wrapped bronze string cords, and red-orange silk tassels. This is an editorial CLOSE-UP of this instrument by itself, taken from the musician's side. Crop in to capture the beautiful tactile gold filigree relief, perfectly taut, individually spaced strings and silk knots. The arc of strings goes diagonally across the composition from the lower-left to the upper-right, where a column of highly detailed red silk tassels hangs from the neck, just to the right of center. Let some of the neck extend outside the frame. The rhythmic diagonal strings and red tassels are the main subject. The red-and-gold soundbox rises gracefully at the right and extends across the lower quarter of the image. The stand is out of frame. A dark, traditional Burmese carved teak chamber is softly out of focus in the background, with a few soft golden lantern bokeh lights on the left. Rich walnut, bronze, ivory and deep red palette. Intimate museum quality photograph shot with a full frame portrait lens, subtle natural warm window light from the left skimming the gilt metal and making the strings sing visibly, delicate shadows. Lush rich and convincing still life with some breathing room, beautiful depth. No person, no hands. No text or typography, watermark, logo, graphic overlay, illustrations, neon or special effects.

</details>
