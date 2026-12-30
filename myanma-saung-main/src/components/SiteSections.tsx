import { useState } from 'react';
import { ArrowLeft, ArrowRight, ArrowUpRight, Github, Mail, ZoomIn } from 'lucide-react';
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from '@/components/ui/accordion';

const contactEmail = import.meta.env.VITE_CONTACT_EMAIL?.trim();

const steps = [
  {
    title: 'Choose a recording',
    image: 'A seated musician with the full harp in view',
    detail: 'Drop a performance video onto the analyzer or choose a file from your device. For a first test, use a short clip with clear audio and a good view of both hands.',
  },
  {
    title: 'Locate the strings',
    image: 'The strings run from the carved soundbox to the arch of the harp',
    detail: 'The analyzer finds both ends of each string in every frame. That gives it a map to follow as the instrument moves.',
  },
  {
    title: 'Follow the fingertips',
    image: 'Close view of the player’s fingertips at the strings',
    detail: 'The analyzer tracks each fingertip as it approaches, touches, and releases a string. A finger can also rest on a string without playing it.',
  },
  {
    title: 'Match movement to sound',
    image: 'The player’s fingers near the upper strings of the harp',
    detail: 'When a note begins, the analyzer compares its timing and pitch with the movement of the fingers and the vibration of nearby strings.',
  },
  {
    title: 'Review the notes',
    image: 'The musician finishing the performance',
    detail: 'Select a marker on the timeline to see that moment in the annotated video. Check estimated notes by ear and download the video for later.',
  },
];

const team = [
  ['Hsu Sandy Hnin', 'Data labeling and model training'],
  ['Phyu Sin Thant', 'Data labeling, model review and video processing'],
  ['Kaung Khant Ko', 'Interface, labeling, vibration analysis, audio and JSON output'],
  ['Htet Aung Shine', 'Hand tracking and string contact detection'],
  ['Kyaw Htet Win', 'Data labeling and note output'],
];

const Architecture = () => (
  <Accordion data-reveal="" type="single" collapsible className="glass mt-8 rounded-3xl px-5 md:px-8">
    <AccordionItem value="architecture" className="border-0">
      <AccordionTrigger className="gap-3 py-6 text-left font-display text-2xl font-medium leading-tight tracking-tight hover:no-underline sm:text-[1.75rem]">
        System architecture and tools
      </AccordionTrigger>
      <AccordionContent className="pb-6">
        <div className="grid items-center gap-8 lg:grid-cols-[2fr_3fr]">
          <dl className="architecture-copy space-y-5">
            <div>
              <dt className="font-semibold">Video processing</dt>
              <dd className="text-muted-foreground">YOLO and OpenCV locate the strings and measure motion. MediaPipe tracks fingertips as they cross each string.</dd>
            </div>
            <div>
              <dt className="font-semibold">Audio analysis</dt>
              <dd className="text-muted-foreground">The pipeline uses librosa to detect when a note begins. It combines audio and video evidence to assign a string and align notes to the beat.</dd>
            </div>
            <div>
              <dt className="font-semibold">Review and export</dt>
              <dd className="text-muted-foreground">The React interface sends video to a FastAPI server. The server caches results, including annotated video, event timestamps, note data and diagnostic JSON files.</dd>
            </div>
          </dl>
          <a
            className="relative block rounded-2xl bg-[#302921] p-5 pb-12 text-white"
            href="/system-architecture-transparent.png"
            target="_blank"
            rel="noreferrer"
          >
            <img
              className="w-full"
              src="/system-architecture-transparent.png"
              alt="Diagram of the video and audio pipelines, their combined predictions and stored results"
              width="3200"
              height="2125"
              loading="lazy"
            />
            <span className="absolute bottom-4 right-5 flex items-center gap-2 text-[.8125rem] font-medium">
              <ZoomIn size={16} /> Open full diagram
            </span>
          </a>
        </div>
      </AccordionContent>
    </AccordionItem>
  </Accordion>
);

const Workflow = () => {
  const [{ step, direction }, setSlide] = useState({ step: 0, direction: 1 });
  const move = (delta: number) => setSlide(current => ({
    step: (current.step + delta + steps.length) % steps.length,
    direction: Math.sign(delta),
  }));

  return (
    <section id="workflow" aria-labelledby="workflow-title" className="home-section">
      <div data-reveal="" className="mb-8 flex flex-wrap items-end justify-between gap-5 md:mb-12">
        <div>
          <p className="eyebrow">Workflow</p>
          <h2 className="home-heading" id="workflow-title">From a pluck to <em>a note</em></h2>
        </div>
        <a href="/analyzer" className="button-glass">
          Open analyzer <ArrowUpRight size={17} aria-hidden="true" />
        </a>
      </div>
      <div className="grid items-center gap-6 lg:grid-cols-[1.15fr_1fr] lg:gap-12">
        <figure data-reveal="" className="glass workflow-still">
          <div className="relative aspect-[16/10] overflow-hidden" data-slide={step} data-direction={direction}>
            {steps.map(({ image }, i) => (
              <img
                key={image}
                className={`absolute inset-0 size-full object-cover ${i === step ? 'opacity-100' : 'opacity-0'}`}
                loading="lazy"
                alt={i === step ? image : ''}
                width="1280"
                height="720"
                src={`/workflow/step-${i + 1}.webp`}
              />
            ))}
            <div className="absolute inset-x-0 bottom-0 flex items-end justify-between bg-gradient-to-t from-stone-950/70 to-transparent p-4 pt-12 text-white sm:p-6 sm:pt-16">
              <div className="pb-1 text-sm font-medium tabular-nums" aria-live="polite" aria-atomic="true">
                <span className="sr-only">Step </span>0{step + 1}
                <span className="mx-2 opacity-65">/</span>
                <span className="opacity-85">0{steps.length}</span>
                <span className="sr-only"> {steps[step].title}</span>
                <div aria-hidden="true" className="mt-2 flex gap-1">
                  {steps.map(({ title }, index) => (
                    <span key={title} className={`h-0.5 w-5 rounded-full sm:w-7 ${index === step ? 'bg-white' : 'bg-white/35'}`} />
                  ))}
                </div>
              </div>
              <div className="flex gap-2">
                <button type="button" className="step-arrow" aria-label="Previous step" onClick={() => move(-1)}>
                  <ArrowLeft size={19} />
                </button>
                <button type="button" className="step-arrow" aria-label="Next step" onClick={() => move(1)}>
                  <ArrowRight size={19} />
                </button>
              </div>
            </div>
          </div>
        </figure>

        <Accordion data-reveal="" type="single" value={String(step)} onValueChange={value => move(Number(value) - step)}>
          {steps.map(({ title, detail }, index) => (
            <AccordionItem className="workflow-step" value={String(index)} key={title}>
              <AccordionTrigger className="gap-2 text-left text-base font-semibold tracking-[-.022em] hover:text-[var(--brass)] hover:no-underline sm:text-lg">
                <span className="flex items-center gap-4">
                  <span className="step-number" aria-hidden="true">0{index + 1}</span>
                  <span className="sr-only">Step {index + 1}.</span>
                  {title}
                </span>
              </AccordionTrigger>
              <AccordionContent className="pl-11 text-[.9375rem] leading-relaxed text-muted-foreground sm:text-base">
                {detail}
              </AccordionContent>
            </AccordionItem>
          ))}
        </Accordion>
      </div>
      <Architecture />
    </section>
  );
};

const SiteSections = () => (
  <div className="home-sections">
    <div className="mx-auto w-[89%] max-w-[1200px]">
      <Workflow />

      <section id="about" aria-labelledby="about-title" className="home-section grid gap-9 border-t border-primary/15 lg:grid-cols-[.85fr_1.15fr] lg:gap-16">
        <div data-reveal="">
          <p className="eyebrow">About</p>
          <h2 className="home-heading" id="about-title">The <em>team</em></h2>
          <p className="mt-5 max-w-md leading-relaxed text-muted-foreground sm:text-[1.0625rem]">
            We study how to transcribe Myanmar harp performances. Our work brings together computer vision, audio analysis, and the musical judgment of the player.
          </p>
        </div>
        <dl data-reveal="" className="glass team-list">
          {team.map(([name, role]) => (
            <div key={name} className="grid items-center gap-1 py-5 sm:grid-cols-[2fr_3fr] sm:gap-5">
              <dt className="font-semibold">{name}</dt>
              <dd className="text-muted-foreground">{role}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>

    <section id="contact" aria-labelledby="contact-title" className="home-contact">
      <div data-reveal="" className="mx-auto w-[89%] max-w-[1200px]">
        <p className="eyebrow">Contact</p>
        <h2 className="home-heading" id="contact-title">Get in <em>touch</em></h2>
        <p className="mb-7 mt-4 max-w-sm leading-7 text-white/85">
          Ask the team about the research or share feedback on an analysis.
        </p>
        {contactEmail ? (
          <a className="button-glass" href={`mailto:${contactEmail}?subject=Myanmar%20Harp%20Analysis`}>
            <Mail size={17} aria-hidden="true" /> Email the team
          </a>
        ) : (
          <a className="button-glass" href="https://github.com/taite-ang-saiyin/Myanmar-Harp" target="_blank" rel="noreferrer">
            <Github size={17} aria-hidden="true" /> View on GitHub <ArrowUpRight size={16} aria-hidden="true" />
          </a>
        )}
      </div>
    </section>
  </div>
);

export default SiteSections;
