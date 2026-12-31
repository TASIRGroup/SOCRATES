import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import net from 'node:net';
import { chromium } from 'playwright';

// End-to-end review over a real server and a real browser: a trajectory is admitted,
// single-arm and counterbalanced crossover rosters are built from the declared
// allocation, interactive and timing protocols complete through the interface, and
// exported records carry answers, active intervals, arm assignments, and browsing samples.
test('external input, screenshots, timing, crossover, browsing, answer and export', { timeout: 90000 }, async () => {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const temporary = await mkdtemp(path.join(tmpdir(), 'socrates-ui-test-'));
  const media = path.join(temporary, 'media');
  await mkdir(media);
  const python = process.env.SOCRATES_TEST_PYTHON || 'python';
  const imageProcess = spawn(python, ['-c', 'from PIL import Image; import sys; Image.new("RGB",(16,32),"white").save(sys.argv[1]); Image.new("RGB",(16,32),"black").save(sys.argv[2])',
    path.join(media, 'screen.png'), path.join(media, 'post.png')], { windowsHide: true });
  await new Promise((resolve, reject) => {
    imageProcess.on('error', reject);
    imageProcess.on('exit', code => code === 0 ? resolve() : reject(new Error('fixture generation failed')));
  });
  const free = net.createServer();
  await new Promise(resolve => free.listen(0, '127.0.0.1', resolve));
  const port = free.address().port;
  await new Promise(resolve => free.close(resolve));
  const server = spawn(python, ['-m', 'socrates.web.server', '--runtime-dir', path.join(temporary, 'runtime'),
    '--media-dir', media, '--port', String(port)], { cwd: root, windowsHide: true, stdio: 'pipe' });
  let logs = '';
  server.stdout.on('data', chunk => { logs += chunk; });
  server.stderr.on('data', chunk => { logs += chunk; });
  const url = 'http://127.0.0.1:' + port;
  let browser;
  try {
    let ready = false;
    for (let i = 0; i < 150; i++) {
      try { ready = (await fetch(url + '/api/health')).ok; } catch {}
      if (ready) break;
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    assert.ok(ready, logs);
    const post = async (endpoint, body) => {
      const response = await fetch(url + endpoint, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
      assert.equal(response.status, 200, await response.clone().text());
      return response.json();
    };
    const seedStudy = async body => {
      const fixture = spawn(python, ['-B', '-c',
        'import sys,json; from types import SimpleNamespace; sys.path.insert(0,"tests"); from study_fixtures import seed_study; print(seed_study(SimpleNamespace(runtime_db=sys.argv[1]),json.loads(sys.argv[2])))',
        path.join(temporary, 'runtime', 'reviews.sqlite3'), JSON.stringify(body)], {cwd:root, windowsHide:true});
      let output = '', diagnostic = '';
      fixture.stdout.on('data', chunk => { output += chunk; });
      fixture.stderr.on('data', chunk => { diagnostic += chunk; });
      await new Promise((resolve, reject) => {
        fixture.on('error', reject);
        fixture.on('exit', code => code === 0 ? resolve() : reject(new Error(diagnostic)));
      });
      return {id:output.trim()};
    };
    const trajectory = await post('/api/trajectories', { task_id: 'unit-browser', instruction: 'Inspect the recorded action.',
      task_family:'browser-evidence', environment_version:'test-environment',
      agent_configuration:{model:'external-test-agent'}, evaluator_outcome:{success:false,reason:'The note was not saved.'},
      steps: Array.from({length: 5}, (_, i) => ({action:{type:'tap',tap_position_normalized:{x:.5,y:.5}},pre_screenshot:'screen.png',
        ...(i < 4 ? {post_screenshot:'post.png'} : {}),
        ui_elements_pre:[{text:'Save'}],ui_elements_post:[],
        checker_evidence:{available:true,conditions:[{predicate:'exists',target:'saved-note'}]}})) });
    const study = await seedStudy({ name:'unit-browser-study',
      mode:'interactive', participants:['test-reviewer'], trajectory_ids:[trajectory.id],
      frozen_inputs:{episodes:{[trajectory.id]:{pmf:[.2,.2,.2,.2,.2],costs:{'test-reviewer':[1,1,1,1,1]}}}} });
    browser = await chromium.launch({ headless: true, ...(process.env.SOCRATES_BROWSER_CHANNEL ? {channel:process.env.SOCRATES_BROWSER_CHANNEL} : {}) });
    const page = await browser.newPage({ viewport: {width:1280,height:850} });
    const errors = [];
    const requests = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', r => { if (r.url().includes('/api/')) requests.push(new URL(r.url()).pathname); });
    await page.goto(url + '/monitor?view=run');
    assert.equal(await page.title(),'SOCRATES Review');
    await page.getByRole('navigation',{name:'SOCRATES workspace',exact:true}).waitFor();
    await page.getByRole('button',{name:'Step timing',exact:true}).click();
    assert.equal(new URL(page.url()).searchParams.get('view'),'random');
    await page.getByRole('button',{name:'Interactive review',exact:true}).click();
    assert.equal(new URL(page.url()).searchParams.get('view'),'run');
    // Build the 100-trajectory stratified pool including matched H_a and H_b halves.
    const people = Array.from({length:6}, (_, i) => `p0${i+1}`);
    const groups = {A:[], B:[], S:[], H:[], H_a:[], H_b:[]};
    const tasks = {}, episodes = {}, duplicate_groups = {};
    for (const group of ['A','B','H']) {
      for (const [bucket, n] of [5,11,31].entries()) {
        const count = (bucket === 1 ? 9 : 8) * (group === 'H' ? 2 : 1);
        for (let i=0;i<count;i++) {
          const task = `formal-browser-${group}-${n}-${i}`;
          const {id} = await post('/api/trajectories', {task_id:task, instruction:'Inspect the recorded action.',
            review_group:group === 'H' ? 'interactive' : 'timing',
            steps:Array.from({length:n}, () => ({action:{type:'wait'},pre_screenshot:'screen.png'}))});
          groups[group].push(id);
          if (group === 'H') {
            (i < count / 2 ? groups.H_a : groups.H_b).push(id);
          }
          tasks[id] = task;
          duplicate_groups[id] = 'content-' + task;
          episodes[id] = {pmf:Array(n).fill(1/n), costs:Object.fromEntries(people.map(p => [p,Array(n).fill(2)]))};
        }
      }
    }
    groups.S = [...groups.A,...groups.B];
    const allocation = {protocol:'socrates-allocation', seed:17, groups, tasks, duplicate_groups};
    const protocol = {allocation, probability_identity:'test-only-MTransition', cost_identity:'test-only-CatBoost',
      cost_fit_fold:'A', cost_fit_task_ids:groups.A.map(id => tasks[id]), episodes};
    await page.getByText('Study setup and export',{exact:true}).click();
    assert.equal(await page.getByLabel('Source dataset',{exact:true}).count(),0);
    // 1) Create a single-arm interactive study through the UI.
    await page.getByLabel('Study name',{exact:true}).fill('formal-browser-study');
    await page.getByLabel('Shared allocation and runtime inputs JSON',{exact:true}).fill(JSON.stringify(protocol));
    await page.getByRole('button',{name:'Create fixed study roster',exact:true}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('option')].some(o => o.textContent === 'RQ1: 6 reviewers × 50 trajectories'));
    const formalStudy = (await (await fetch(url+'/api/random-inspection/studies')).json()).find(s => s.name === 'formal-browser-study');
    const formalExport = await (await fetch(url+'/api/random-inspection/studies/'+formalStudy.id+'/export')).json();
    assert.equal(formalExport.study.configuration_version,'socrates-study');
    assert.equal(formalExport.study.protocol,'interactive-review');
    assert.equal(formalExport.study.query_budget,8);
    assert.equal(formalExport.study.block_size,5);
    assert.deepEqual(formalExport.study.trajectory_ids,groups.H);
    assert.equal(Object.keys(formalExport.study.frozen_inputs.episodes).length,50);
    // 2) Create a counterbalanced crossover study through the UI and verify it appears and runs.
    await page.getByLabel('Comparison arm',{exact:true}).selectOption('probability');
    await page.getByLabel('Study name',{exact:true}).fill('crossover-browser-study');
    await page.getByRole('button',{name:'Create fixed study roster',exact:true}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('option')].some(o => o.textContent === 'RQ1 crossover (probability): 6 reviewers × 50 trajectories'));
    const crossoverStudy = (await (await fetch(url+'/api/random-inspection/studies')).json()).find(s => s.name === 'crossover-browser-study');
    assert.equal(crossoverStudy.protocol,'interactive-crossover');
    assert.equal(crossoverStudy.control_policy,'probability');
    await page.locator('select').first().selectOption(crossoverStudy.id);
    await page.locator('select').nth(1).selectOption('p01');
    await page.getByRole('button', {name:'Start / resume review',exact:true}).click();
    await page.getByRole('button', {name:'Start review',exact:true}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent === 'at' && !b.disabled));
    await page.getByText('0/50 trajectories complete · query 1/8',{exact:false}).waitFor();
    await page.getByRole('button',{name:'Save and exit',exact:true}).click();
    const invalid = await fetch(url+'/api/random-inspection/studies', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:'invalid-preview',mode:'interactive',participants:['test-reviewer'],trajectory_ids:[trajectory.id]})});
    assert.equal(invalid.status,422);
    for (const name of ['Device execution', 'Agent recovery', 'Administration']) {
      assert.equal(await page.getByRole('button', {name,exact:true}).count(), 0);
    }
    await page.locator('select').first().selectOption(study.id);
    await page.locator('select').nth(1).selectOption('test-reviewer');
    await page.getByRole('button', {name:'Start / resume review',exact:true}).click();
    await page.getByRole('button', {name:'Start review',exact:true}).click();
    await page.waitForFunction(() => {
      const buttons = [...document.querySelectorAll('button')];
      return buttons.some(b => b.textContent === 'at' && !b.disabled);
    });
    assert.ok(await page.locator('span[aria-label^="Tap location"]').count() >= 1);
    const inspector = page.locator('aside').last();
    assert.equal(await page.getByLabel('Root probability for step', {exact:false}).count(),5);
    assert.equal(await page.getByLabel('Root probability for step 1', {exact:true}).innerText(),'20.0%');
    const summary = inspector.getByLabel('Probability summary',{exact:true});
    assert.ok((await summary.innerText()).includes('Maximum'));
    assert.ok((await summary.innerText()).includes('Cumulative'));
    assert.ok((await summary.innerText()).includes('Average'));
    const evidence = inspector.getByLabel('Checkpoint evidence',{exact:true});
    await evidence.locator('summary').filter({hasText:'UI structure · before'}).click();
    assert.ok((await evidence.innerText()).includes('Save'));
    await evidence.locator('summary').filter({hasText:'UI structure · after'}).click();
    await evidence.getByText('No UI elements recorded.',{exact:true}).waitFor();
    await evidence.locator('summary').filter({hasText:'Checker evidence'}).click();
    assert.ok((await evidence.innerText()).includes('saved-note'));
    assert.equal(await inspector.getByRole('button', {name:'Revisit',exact:true}).isDisabled(),true);
    for (const name of ['Reset step','Reset trajectory','Resume','Pause'])
      assert.equal(await inspector.getByRole('button',{name,exact:true}).count(),0);
    // Leaving the window pauses the clock; returning to it resumes the same interval.
    await page.evaluate(() => window.dispatchEvent(new Event('blur')));
    await page.getByText('Paused',{exact:true}).waitFor();
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent==='at' && !b.disabled));
    if (process.env.SOCRATES_SCREENSHOT) await page.screenshot({path:process.env.SOCRATES_SCREENSHOT});
    await page.locator('[aria-label="Full trajectory"]').hover();
    await page.mouse.wheel(0, 500);
    await page.waitForTimeout(650);
    await page.getByRole('button', {name:'before', exact:true}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent === 'at' && !b.disabled));
    assert.equal(await inspector.getByRole('button', {name:/Revisit step/}).count(),1);
    assert.equal(await inspector.getByLabel('Revisit step',{exact:true}).isEnabled(),true);
    await page.getByRole('button', {name:'uncertain', exact:true}).click();
    await inspector.getByRole('button', {name:/Revisit step/}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent === 'at' && !b.disabled));
    await page.getByRole('button', {name:'at', exact:true}).click();
    await page.getByText('Review complete. Thank you; your answers have been saved.', {exact:true}).waitFor();
    const exported = await (await fetch(url + '/api/random-inspection/studies/' + study.id + '/export')).json();
    const result = exported.sessions['test-reviewer'].reviews[trajectory.id];
    assert.equal(result.state.queries, 3);
    assert.equal(result.state.status, 'resolved');
    assert.ok(result.state.seconds > 0);
    assert.ok(result.state.events.every(e => e.interface_version === 'socrates-review-ui'));
    assert.equal(exported.study.episodes[0].evaluator_outcome.reason,'The note was not saved.');
    assert.equal(exported.reviews[0].sessions[0].queries,3);
    assert.ok(result.browsing.some(b => b.samples.some(s => s.wheel_delta_y > 0)));
    assert.ok(result.browsing.some(b => b.samples.some(s => s.scroll_distance_px > 0)));
    // Five completed trajectories close a block.
    const blockTrajectories = [];
    for (let i = 0; i < 6; i++) {
      blockTrajectories.push((await post('/api/trajectories', {task_id:'block-'+i, instruction:'Inspect the recorded action.',
        review_group:'interactive', steps:[{action:{type:'tap'},pre_screenshot:'screen.png',
          ...(i % 2 ? {checker_evidence:{available:false,conditions:[{predicate:'exists',target:'unavailable-note'}]}} : {})}]})).id);
    }
    const blockStudy = await seedStudy({name:'unit-block-study', mode:'interactive',
      participants:['test-reviewer'], trajectory_ids:blockTrajectories,
      frozen_inputs:{episodes:Object.fromEntries(blockTrajectories.map(id => [id,{pmf:[1],costs:{'test-reviewer':[1]}}]))}});
    await page.goto(url+'/monitor?view=run');
    await page.locator('select').first().selectOption(blockStudy.id);
    await page.locator('select').nth(1).selectOption('test-reviewer');
    await page.getByRole('button',{name:'Start / resume review',exact:true}).click();
    for (let i = 0; i < 5; i++) {
      await page.getByRole('button',{name:'Start review',exact:true}).click();
      await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent==='at' && !b.disabled));
      assert.equal(await page.getByLabel('Checkpoint evidence',{exact:true}).count(),0);
      await page.getByRole('button',{name:'at',exact:true}).click();
    }
    await page.getByRole('heading',{name:'Block 1 complete',exact:true}).waitFor();
    assert.equal(await page.getByRole('button',{name:'Start review',exact:true}).count(),0);
    assert.equal(await page.getByRole('button',{name:'at',exact:true}).count(),0);
    const breakState = await (await fetch(url+'/api/random-inspection/studies/'+blockStudy.id+'/export')).json();
    assert.equal(Object.keys(breakState.sessions['test-reviewer'].reviews).length,5);
    await page.getByRole('button',{name:'Save and exit',exact:true}).click();
    await page.getByRole('button',{name:'Start / resume review',exact:true}).click();
    await page.getByRole('heading',{name:'Block 1 complete',exact:true}).waitFor();
    await page.getByRole('button',{name:'Continue',exact:true}).click();
    await page.getByRole('button',{name:'Start review',exact:true}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent==='at' && !b.disabled));
    await page.getByRole('button',{name:'at',exact:true}).click();
    await page.getByText('Review complete. Thank you; your answers have been saved.',{exact:true}).waitFor();
    // Step timing protocol (RQ2–4).
    const timingStudy = await seedStudy({ name:'unit-timing-study', mode:'random', fold:'A',
      participants:['test-reviewer'], trajectory_ids:[trajectory.id],
      frozen_inputs:{episodes:{[trajectory.id]:{pmf:[.2,.2,.2,.2,.2]}}} });
    await page.goto(url + '/monitor?view=random');
    assert.equal(await page.getByText('Import external trajectory JSON',{exact:true}).count(),0);
    await page.locator('select').first().selectOption(timingStudy.id);
    await page.locator('select').nth(1).selectOption('test-reviewer');
    await page.getByRole('button',{name:'Start / resume review',exact:true}).click();
    const assertUntimedPreview = async (id, answers = 0) => {
      await page.getByRole('heading',{name:'Task details',exact:true}).waitFor();
      assert.equal(await page.getByRole('button',{name:'at',exact:true}).count(),0);
      await page.evaluate(() => { window.dispatchEvent(new Event('blur')); window.dispatchEvent(new Event('focus')); });
      await page.waitForTimeout(200);
      const exported = await (await fetch(url+'/api/random-inspection/studies/'+id+'/export')).json();
      const state = exported.sessions['test-reviewer'];
      assert.equal(state.clock,null);
      assert.equal(state.seconds,0);
      assert.equal(Object.keys(state.answers).length,answers);
      assert.equal(state.events.filter(e => e.kind === 'ready' && e.ordinal === state.cursor).length,0);
      assert.equal(state.browsing.filter(batch => batch.ordinal === state.cursor).length,0);
    };
    await assertUntimedPreview(timingStudy.id);
    await page.getByRole('button',{name:'Save and exit',exact:true}).click();
    await page.getByRole('button',{name:'Start / resume review',exact:true}).click();
    await assertUntimedPreview(timingStudy.id);
    await page.getByRole('button',{name:'Start review',exact:true}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent==='at' && !b.disabled));
    for (const name of ['Reset step','Reset trajectory','Last','Re-annotate'])
      assert.equal(await page.getByRole('button',{name,exact:true}).count(),0);
    const trajectoryEvidence = page.getByRole('region',{name:'Trajectory evidence',exact:true});
    assert.ok((await trajectoryEvidence.innerText()).includes('browser-evidence'));
    assert.ok((await trajectoryEvidence.innerText()).includes('test-environment'));
    assert.ok((await trajectoryEvidence.innerText()).includes('The note was not saved.'));
    await trajectoryEvidence.getByText('Agent configuration',{exact:true}).click();
    assert.ok((await trajectoryEvidence.innerText()).includes('external-test-agent'));
    await page.getByText('State after step 1',{exact:true}).click();
    const postImage = page.getByRole('img',{name:'State after step 1',exact:true});
    assert.ok((await postImage.getAttribute('src')).includes('post.png'));
    await page.getByText('State after step 5',{exact:true}).click();
    assert.ok((await page.locator('figure').filter({has:page.getByText('State after step 5',{exact:true})}).innerText()).includes('State unavailable'));
    await page.getByRole('button',{name:'at',exact:true}).click();
    await page.getByText('1/5 answers saved',{exact:false}).waitFor();
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent==='at' && !b.disabled));
    await page.getByRole('button',{name:'before',exact:true}).click();
    await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent==='at' && !b.disabled));
    await page.getByText('2/5 answers saved',{exact:false}).waitFor();
    await page.getByRole('button',{name:'Save and exit',exact:true}).click();
    await page.getByRole('button',{name:'Start / resume review',exact:true}).waitFor();
    const timingResult = await (await fetch(url+'/api/random-inspection/studies/'+timingStudy.id+'/export')).json();
    assert.equal(Object.keys(timingResult.sessions['test-reviewer'].answers).length,2);
    assert.equal(timingResult.sessions['test-reviewer'].answers['0'].answer,'at');
    assert.equal(timingResult.sessions['test-reviewer'].answers['1'].answer,'before');
    const timingEvents = timingResult.sessions['test-reviewer'].events;
    assert.deepEqual(timingEvents.filter(e => e.kind === 'answer').map(e => e.answer), ['at','before']);
    assert.ok(timingEvents.filter(e => e.kind === 'answer').every(e => e.interface_version === 'socrates-review-ui'));
    assert.ok(timingEvents.some(e => e.kind === 'active_interval' && e.seconds > 0));
    const previewIds = [];
    for (let i=0;i<2;i++) {
      const item = await post('/api/trajectories',{task_id:`preview-${i}`,instruction:`Preview task ${i}.`,
        steps:[{action:{type:'tap'},pre_screenshot:'screen.png'}]});
      previewIds.push(item.id);
    }
    const previewStudy = await seedStudy({name:'preview-transitions',mode:'random',fold:'B',
      participants:['test-reviewer'],trajectory_ids:previewIds,
      frozen_inputs:{episodes:Object.fromEntries(previewIds.map(id => [id,{pmf:[1]}]))}});
    await page.reload();
    await page.locator('select').first().selectOption(previewStudy.id);
    await page.locator('select').nth(1).selectOption('test-reviewer');
    await page.getByRole('button',{name:'Start / resume review',exact:true}).click();
    for (let i=0;i<2;i++) {
      await assertUntimedPreview(previewStudy.id,i);
      await page.getByText(`RQ2–4 · Test trajectory ${i+1}/2`,{exact:true}).waitFor();
      await page.getByRole('button',{name:'Start review',exact:true}).click();
      await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent==='at' && !b.disabled));
      await page.getByRole('button',{name:'at',exact:true}).click();
    }
    await page.getByText('Review complete. Thank you; your answers have been saved.',{exact:true}).waitFor();
    assert.ok(!requests.some(p => /^\/api\/(custom|android-world|mobile-world|run\/)/.test(p)), requests.join('\n'));
    assert.ok(!/[\u4e00-\u9fff]/.test(await page.locator('body').innerText()));
    assert.deepEqual(errors, []);
  } finally {
    if (browser) await browser.close();
    server.kill();
    await new Promise(resolve => server.exitCode !== null ? resolve() : server.once('exit', resolve));
    assert.equal(path.dirname(path.resolve(temporary)), path.resolve(tmpdir()));
    assert.ok(path.basename(temporary).startsWith('socrates-ui-test-'));
    await rm(temporary, {recursive:true, force:true});
  }
});
