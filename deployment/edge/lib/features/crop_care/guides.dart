const guides = {
  'Cotton': (
    site: 'Warm, sunny, frost-free season. Use deep, well-drained black soil or loam, roughly pH 6.0–7.5. Provide outlets before monsoon rain.',
    plant: 'For rainfed kharif cotton, sow certified locally suitable seed after dependable rain moistens the root zone. Irrigated northern sowing can precede the monsoon. Follow hybrid spacing and refuge directions.',
    water: 'Check establishment after crusting rain. Keep moisture steady from first flower buds through boll filling. Drain standing water and ease watering as bolls open.',
    feed: 'Thin crowded seedlings early. Split nitrogen by local growth targets and check potassium supply at boll set. Excess nitrogen delays maturity and encourages sucking pests.',
    protect: 'Check leaf undersides for whitefly and jassids. Inspect rosette flowers and sample bolls for pink bollworm. Use local trap alerts and end the crop on time to break carryover.',
    finish: 'Pick fully open dry bolls after dew clears. Keep stained lint separate. Avoid prolonged ratooning. Seek help for sudden wilt, shedding of young bolls or clustered leaf curl.',
  ),
  'Maize': (
    site: 'Warm sunshine and aerated loam, around pH 6.0–7.5. Seedlings tolerate little ponding. Use raised rows with drainage outlets on heavy land.',
    plant: 'Sow at reliable kharif rains or in an irrigated rabi window suited to your district. Place seed uniformly in moist soil and thin to the hybrid stand recommendation.',
    water: 'Drain after storms. Protect tasselling, silk emergence and early grain fill from drought. Inspect soil below the surface before irrigating.',
    feed: 'Control weeds before canopy closure. Apply soil-test phosphorus and potassium at planting as advised. Split nitrogen around knee height and before tasselling. Avoid fertiliser touching seed.',
    protect: 'Inspect new whorls for feeding and lower leaves for spots after humid weather. Rotate with a non-grass crop, control volunteer maize and conserve predators.',
    finish: 'For grain, check for a black layer at the kernel base and dry husks. Dry grain promptly. Never mix mouldy ears into sound grain. Seek advice for ear mould, widespread streaking or dead central shoots.',
  ),
  'Potato': (
    site: 'Cool weather and loose, well-drained sandy loam. A mildly acidic range near pH 4.8–5.4 suits TNAU hill guidance. Confirm local targets before liming.',
    plant: 'Plant certified healthy seed tubers on ridges in the cool rabi season in northern plains. Hill dates vary with altitude and frost. Avoid fields recently under tomato or potato.',
    water: 'Keep ridges evenly moist during tuber initiation and bulking. Avoid drought followed by flooding, which can split tubers. Reduce irrigation as tops mature.',
    feed: 'Use well-rotted organic matter and soil-test potassium. Complete locally advised nitrogen splits with earthing up, before the canopy closes. Cover exposed tubers to prevent greening.',
    protect: 'Inspect lower leaves after dew. Remove volunteer plants and cull piles safely. Check aphids on young shoots and repair ridge cracks to reduce tuber moth access.',
    finish: 'Lift when skins resist rubbing and soil is workable. Avoid bruising and sunlight. Separate green or rotting tubers. Seek urgent advice for rapid wet blight, stem collapse or foul-smelling rot.',
  ),
  'Rice': (
    site: 'Warm conditions. For bunded lowland rice use level, moisture-retentive clay loam near pH 5.5–6.5 with a controllable outlet. Upland rice needs good drainage.',
    plant: 'Match duration to kharif monsoon onset and expected water supply. Use irrigated dry-season windows only where reliable. Establish a clean nursery and transplant vigorous seedlings at local spacing.',
    water: 'Use shallow water during transplant establishment. After rooting, allow intermittent drying where locally recommended. Avoid water stress at panicle initiation and flowering. Drain before harvest when grain is mature.',
    feed: 'Check tillering and use a leaf colour chart with local guidance for nitrogen splits. Balance potassium. Heavy late nitrogen favours dense growth, lodging and sheath disease.',
    protect: 'Check tiller bases for hoppers and sheath lesions, folded leaves for larvae and panicles for empty heads. Plant together within the locality where possible. Retain spiders and avoid routine early sprays.',
    finish: 'Harvest when roughly 80–85% of grains are straw coloured. Thresh and dry promptly. Seek advice for patches of wilting, white heads or smut balls. Keep affected grain separate.',
  ),
  'Tomato': (
    site: 'Sunny, mild weather with well-drained organic-rich loam around pH 6.5–7.5. Use raised beds during wet periods. Heat can reduce fruit set.',
    plant: 'Use a district planting window that avoids extreme heat at flowering and frost. In parts of Tamil Nadu, nurseries start May–June or November–December. Harden healthy seedlings and transplant in cool hours.',
    water: 'Water at the base after planting. Maintain even root moisture through flowering and fruit expansion. Moisture swings contribute to cracking and blossom-end rot.',
    feed: 'Stake early and mulch after establishment. Split nitrogen according to local recommendations and check potassium during fruit load. Avoid pushing leafy growth at the expense of flowers.',
    protect: 'Keep foliage off soil, avoid working wet plants and rotate away from solanaceous crops. Check new shoots for whiteflies and fruit for borer holes. Collect damaged fruit and conserve predators.',
    finish: 'Pick at colour break for transport or near ripe for local sale. Keep fruit shaded in clean crates. Ask for help with sudden wilt in moist soil, rapid leaf collapse or curling across rows.',
  ),
  'Wheat': (
    site: 'Cool vegetative growth followed by dry, mild ripening. Choose a level, well-drained loam near pH 6.5–7.5. Avoid waterlogged depressions.',
    plant: 'In northern plains, aim for the district rabi sowing window, often November. Choose a variety suited to timely or late sowing. Drill clean seed evenly into a firm moist bed.',
    water: 'In irrigated plains prioritise crown-root initiation, often 20–25 days after timely sowing. Protect heading, flowering and milk stage when water allows. Avoid flooding and late irrigation that promotes lodging.',
    feed: 'Check stand and weeds during tillering. Use soil-test basal nutrients and split nitrogen with early irrigations under local advice. Avoid late excess nitrogen.',
    protect: 'Use locally rust-resistant varieties. Inspect cool damp patches for yellow stripes and check ears for aphids. Count ladybirds and other predators before deciding on control.',
    finish: 'Harvest when straw is golden and grain hard. Dry before storage and check for insects. Seek quick advice for new rust patches, bleached heads or sudden lodging.',
  ),
};

// Keys follow the exported label text. Healthy uses the crop prevention section.
const conditions = {
  'Cotton': {
    'Bacterial Blight': 'Angular water-soaked spots bounded by veins can darken. Check for black streaks on stems and sunken boll lesions. Avoid handling wet plants and use clean seed and resistant varieties next season.',
    'Curl Virus': 'Look for thick veins, curled leaves and small leaf-like outgrowths underneath. Compare with mite or herbicide injury. Monitor whiteflies and remove weed hosts. Sprays cannot cure infected plants.',
  },
  'Maize': {
    'Curvularia Leaf Spot': 'Small round tan spots may have dark rims and pale halos. Compare several leaf ages. Rotate away from maize and ask for confirmation if spots merge near ear leaves.',
    'Leaf Spot': 'This broad label does not identify the cause. Check whether marks follow veins or occur evenly after spraying. Photograph both surfaces and note recent inputs before seeking advice.',
    'Maydis Leaf Blight': 'Tan, often rectangular lesions tend to stay between veins. Check lower leaves after warm humid weather. Rotate crops and choose a locally resistant hybrid.',
    'Sorghum Downy Mildew': 'Young plants may show broad pale stripes, white growth beneath leaves at dawn and later shredding. Mark suspect plants and ask about early removal. Avoid successive sorghum and maize.',
    'Streak Virus': 'Fine pale lines running along veins may merge into bands. Nutrient injury and other viruses can look similar. Check for leafhoppers and request local confirmation before attributing symptoms to this virus.',
    'Turcicum Leaf Blight': 'Long grey-green cigar-shaped lesions can cross veins and turn tan. Inspect leaves around the ear after cool wet spells. Use resistant hybrids and rotate away from maize.',
  },
  'Potato': {
    'Early Blight': 'Older leaves may develop brown target rings with yellowing. Check for stressed plants. Avoid prolonged leaf wetness and rotate away from potato and tomato.',
    'Late Blight': 'Rapidly expanding wet dark patches may show white growth underneath at the edge on humid mornings. Avoid overhead irrigation and moving infected material. Contact extension the same day.',
  },
  'Rice': {
    'Bacterial Leaf Blight': 'Water-soaked streaks from tips or margins turn straw coloured with wavy edges. Avoid clipping seedling tips, moving drainage water to clean plots and excess nitrogen.',
    'Brown Spot': 'Oval brown spots often develop pale centres. Check root stress and soil fertility before adding nutrients. Use clean seed and maintain reliable water supply.',
    'False Smut': 'Individual grains turn into swollen yellow-orange balls that darken to green-black. Separate affected heads from seed and food lots. Ask about safe disposal and next-season management before booting.',
    'Leaf Blast': 'Spindle-shaped spots with grey centres and dark ends may expand. Inspect nodes and panicle necks urgently. Avoid drought stress and heavy nitrogen topdressing.',
    'Leaf Sheath Blight': 'Oval green-grey lesions near the waterline may climb neighbouring sheaths. Inspect dense patches. Avoid excess nitrogen and use recommended spacing next season.',
  },
  'Tomato': {
    'Leaf Blight': 'This label covers several possible causes. Compare dry ringed spots with rapidly spreading wet lesions. Keep foliage dry, clean tools and seek same-day advice if stems or fruit darken quickly.',
    'Septoria Leaf Spot': 'Many tiny pale-centred spots with dark borders and black pinpoints often start low. Remove affected lower leaves when dry without stripping the canopy. Mulch to limit splash.',
  },
  'Wheat': {
    'Brown Rust': 'Scattered orange-brown powdery pustules usually appear on the upper leaf surface. Inspect flag leaves and alert extension early. Control volunteer wheat between seasons.',
    'Yellow Rust': 'Yellow powdery pustules form lines along veins, often in cool patches. Mark the patch and notify extension promptly. Check neighbouring rows and use locally recommended resistant seed.',
  },
};
const insects = {
  'Maize': {
    'Aphids': 'Colonies cluster on tender leaves and tassels, sometimes with sticky honeydew. Check for predators and parasitised aphids. Recheck colony growth before acting.',
    'Fall Armyworm': 'Look for window-like scraping, ragged whorl holes and fresh frass. Inspect inside several whorls for live larvae. Hand-remove accessible egg masses where practical and use local scouting thresholds.',
  },
  'Rice': {
    'Leaf Folder': 'Open folded leaves to check for a larva and white scraped bands. Count fresh injury on upper leaves near heading. Conserve natural enemies and avoid treating old scars.',
    'Rice Skipper': 'Look for leaves stitched into shelters, ragged feeding from margins and a caterpillar with a large head. Inspect shelters for live larvae and hand-remove isolated infestations where practical.',
    'White Stem Borer': 'A dead central shoot or empty white panicle can indicate boring. Split a damaged tiller to check tunnels. White adult moths can be a clue. Ask for species confirmation and manage infested stubble after harvest.',
    'Yellow Stem Borer': 'Check dead central shoots or white heads for entry holes and frass. Look for buff hair-covered egg masses on leaves. Remove isolated egg masses where feasible. Damage alone cannot identify the borer species.',
  },
};

const mistakes = {
  'Cotton': 'Do not keep an exhausted crop standing for a few late bolls. This can carry pink bollworm into the next season. Keep wet cotton out of storage.',
  'Maize': 'Avoid sowing into saturated furrows or delaying water until silks dry. Never judge active whorl damage from old holes alone.',
  'Potato': 'Do not plant market tubers of unknown health or leave tubers uncovered. Avoid fresh manure and sudden heavy irrigation during bulking.',
  'Rice': 'Avoid deep continuous flooding of young transplants and excessive seedlings per hill. Do not add nitrogen automatically when a patch turns yellow. Check roots and pests first.',
  'Tomato': 'Avoid overcrowding, repeated overhead watering and pruning wet plants. Check moisture fluctuations before treating blossom-end rot as an infection.',
  'Wheat': 'Avoid delayed sowing with a long-duration variety and missing the first critical irrigation. Do not mistake yellow rust stripes for nitrogen deficiency.',
};
