/* ocean_waves.frag — Ocean surface fragment shader
   OGRE 1.9 / Gazebo 11, GLSL 1.20 compatible
*/
#version 120

uniform sampler2D diffuseMap;   /* ocean_diffuse.png  — unit 0 */
uniform sampler2D normalMap;    /* ocean_normal.png   — unit 1 */
uniform vec3      sunDirection; /* normalized light dir (world space) */
uniform vec3      cameraPos;

varying vec2  vTexCoord0;
varying vec2  vTexCoord1;
varying vec3  vNormal;
varying float vFoam;
varying float vDepth;

void main() {
    /* Sample two detail layers at different UV scales for wave pattern */
    vec4 diff0 = texture2D(diffuseMap, vTexCoord0 * 1.0);
    vec4 diff1 = texture2D(diffuseMap, vTexCoord1 * 2.5);
    vec4 diffuse = mix(diff0, diff1, 0.45);

    /* Normal from map — two layers blended */
    vec3 n0 = texture2D(normalMap, vTexCoord0 * 1.5).rgb * 2.0 - 1.0;
    vec3 n1 = texture2D(normalMap, vTexCoord1 * 3.0).rgb * 2.0 - 1.0;
    vec3 bumpNormal = normalize(mix(vNormal, normalize(n0 + n1), 0.55));

    /* Deep-water base colour */
    vec3 deepColor    = vec3(0.04, 0.18, 0.42);
    vec3 shallowColor = vec3(0.08, 0.35, 0.60);
    vec3 baseColor    = mix(deepColor, shallowColor, vDepth * 0.7);

    /* Blend with diffuse texture (whitecaps) */
    vec3 oceanColor = mix(baseColor, diffuse.rgb, 0.45);

    /* Diffuse lighting */
    vec3  L    = normalize(vec3(-0.4, 0.15, 0.85));   /* sun direction */
    float diff = max(dot(bumpNormal, L), 0.0);
    vec3  lit  = oceanColor * (0.35 + 0.65 * diff);

    /* Specular — bright sun glint on waves */
    vec3  V     = normalize(vec3(0.0, 0.0, 1.0));     /* camera approx */
    vec3  H     = normalize(L + V);
    float spec  = pow(max(dot(bumpNormal, H), 0.0), 120.0);
    vec3  specC = vec3(1.0, 0.97, 0.88) * spec * 0.90;

    /* Fresnel — more reflective at grazing angles */
    float fresnel = pow(1.0 - max(dot(bumpNormal, V), 0.0), 4.0);
    vec3  skyRef  = vec3(0.55, 0.72, 0.90);
    lit = mix(lit, skyRef, fresnel * 0.45);

    /* Foam (white patches on crest) */
    vec3  foamColor = vec3(0.92, 0.95, 0.98);
    lit = mix(lit, foamColor, vFoam * 0.75);

    /* Add specular on top */
    lit += specC;

    gl_FragColor = vec4(clamp(lit, 0.0, 1.0), 0.88);
}
